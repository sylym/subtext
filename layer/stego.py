# Copyright (c) 2025 The SubText Project Contributors
# SubText is licensed under Mulan PubL v2.
# You can use this software according to the terms and conditions of the Mulan PubL v2.
# You may obtain a copy of Mulan PubL v2 at:
#          http://license.coscl.org.cn/MulanPubL-2.0
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PubL v2 for more details.

import math
import asyncio
import numpy as np
from typing import List, Dict, Tuple, Optional, AsyncGenerator
from llmc.executor import Executor
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import SamplingParams, RequestOutputKind, CompressionMode

class VLLMSteganography:
    def __init__(self):
        self.engine = None
        self.adg_thresholds = [(99.0, 4)]
        self.top_p = 0.8
        self.sentence_end_chars = ['. ', '? ', '! ', '。', '？', '！', '……', '… ', '．', '‼', '⁇', '⁉', '⁈']

    async def attach(self):
        try:
            self.engine = await Executor.instance()
        except RuntimeError:
            raise RuntimeError("Executor not initialized.")

    def _calc_entropy(self, logprobs: Dict[int, float]) -> float:
        probs = [math.exp(lp) for lp in logprobs.values()]
        sum_probs = sum(probs)
        entropy = 0.0
        if sum_probs > 0:
            norm_probs = [p / sum_probs for p in probs]
            for p in norm_probs:
                if p > 0:
                    entropy -= p * math.log2(p)
        return entropy

    def _get_dynamic_capacity(self, entropy: float, adg_thresholds: List[Tuple[float, int]]) -> int:
        for threshold, bits in adg_thresholds:
            if entropy < threshold:
                return bits
        if adg_thresholds:
            return adg_thresholds[-1][1]
        return 1

    async def _get_step_data(self, context_ids: List[int], is_invariant: bool = True) -> Tuple[List[int], Dict[int, float], int]:
        if is_invariant:
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=256,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
                compression_mode=CompressionMode.ENCODE,
                threshold=256
            )
        else:
            sampling_params = SamplingParams(
                temperature=1.0,
                max_tokens=1,
                logprobs=256,
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY
            )
        last_output = None
        async for req_out in self.engine.generate(context_ids, sampling_params):
            last_output = req_out

        if not last_output or not last_output.outputs:
            raise RuntimeError("Failed to get model output.")

        logprob_token_ids, logprobs, _ = last_output.outputs[0].logprobs
        generated_token_id = logprob_token_ids[0][0]
        logprob_token_ids = logprob_token_ids[0][1:]
        return logprob_token_ids, dict(zip(logprob_token_ids, logprobs[0][1:])), generated_token_id

    def _filter_candidates(self, context_ids: List[int], candidate_ids: List[int],
                           logprobs: Dict[int, float], required_k: int, adg_thresholds: List[Tuple[float, int]]) -> List[int]:
        valid_candidates = []
        context_text = self.engine.decode(context_ids)
        cumulative_prob = 0.0
        top_p_cands = []

        total_prob_mass = math.fsum(math.exp(logprobs.get(id, -float('inf'))) for id in candidate_ids)

        for cid in candidate_ids:
            p = math.exp(logprobs.get(cid, -float('inf'))) / total_prob_mass
            cumulative_prob += p
            top_p_cands.append(cid)
            if cumulative_prob >= self.top_p:
                break

        if adg_thresholds == self.adg_thresholds:
            check_list = top_p_cands
        else:
            check_list = top_p_cands if len(top_p_cands) >= required_k else candidate_ids

        for cand_id in check_list:
            token_text = self.engine.decode([cand_id])
            if not token_text: continue

            new_text = context_text + token_text
            re_encoded = self.engine.encode(new_text)

            if len(re_encoded) == len(context_ids) + 1 and re_encoded[-1] == cand_id:
                valid_candidates.append(cand_id)
                if len(valid_candidates) >= required_k:
                    break

        return valid_candidates

    async def embed_bits(self, prompt: str, bits_stream: bytes, auto_complete: bool = True, auto_adg_thresholds: bool = True, custom_header_bits: str = "", max_finish_tokens: int = 64, sentence_end_chars: Optional[List[str]] = None) -> AsyncGenerator[dict, None]:
        if len(bits_stream) == 0:
            raise ValueError("No data to embed.")

        if not all(c in '01' for c in custom_header_bits):
            raise ValueError("custom_header_bits must only contain '0' and '1'.")

        data_int = int.from_bytes(bits_stream, byteorder='big')
        bit_string = bin(data_int)[2:].zfill(len(bits_stream) * 8)

        B = len(bits_stream)
        L = len(bit_string)
        if 0 < B <= 256:
            length_header = "0" + format(B - 1, "08b")
        else:
            if L >= 2**32:
                raise ValueError("Payload too large for 32-bit length header.")
            length_header = "1" + format(L, "032b")

        input_ids = self.engine.encode(prompt)
        generated_ids = list(input_ids)

        profiling_share = 15.0 if auto_adg_thresholds else 0.0
        completion_share = 5.0 if auto_complete else 0.0
        embedding_share = 100.0 - profiling_share - completion_share

        current_progress_base = 0.0

        adg_thresholds = []
        if auto_adg_thresholds:
            flag_bit = "1"
            new_adg_thresholds = []
            async for msg in self.suggest_thresholds(generated_ids.copy(), is_embed=True, progress_range=(current_progress_base, current_progress_base + profiling_share)):
                if msg["status"] == "progress":
                    yield msg
                elif msg["status"] == "return":
                    new_adg_thresholds = msg["data"]
            current_progress_base += profiling_share
        else:
            flag_bit = "0"
            new_adg_thresholds = self.adg_thresholds

        bits_stream_str = flag_bit + custom_header_bits + length_header + bit_string
        prompt_len = len(input_ids)
        bit_idx = 0
        total_bits = len(bits_stream_str)
        flag_processed = False

        while bit_idx < total_bits:
            current_percent = round(current_progress_base + (bit_idx / total_bits * embedding_share), 2)
            msg_str = f"Embedding: {bit_idx}/{total_bits} bits"

            candidate_ids, logprobs, _ = await self._get_step_data(generated_ids)
            entropy = self._calc_entropy(logprobs)
            target_bits = self._get_dynamic_capacity(entropy, adg_thresholds)

            needed_count = 2 ** target_bits
            valid_candidates = self._filter_candidates(generated_ids, candidate_ids, logprobs, needed_count, adg_thresholds)

            actual_k = len(valid_candidates)
            if actual_k < 1:
                next_token_id = candidate_ids[0]
            else:
                max_capacity = int(math.log2(actual_k))
                final_bits = min(target_bits, max_capacity)

                if final_bits > 0:
                    chunk_len = final_bits
                    if bit_idx + chunk_len > total_bits:
                        chunk = bits_stream_str[bit_idx:]
                        chunk_val = int(chunk.ljust(chunk_len, '0'), 2)
                        bit_idx = total_bits
                    else:
                        chunk = bits_stream_str[bit_idx : bit_idx + chunk_len]
                        chunk_val = int(chunk, 2)
                        bit_idx += chunk_len

                    next_token_id = valid_candidates[chunk_val]

                    if not flag_processed:
                        flag_processed = True
                        adg_thresholds = new_adg_thresholds
                else:
                    next_token_id = valid_candidates[0]

            generated_ids.append(next_token_id)

            new_token_text = self.engine.decode([next_token_id])
            yield {
                "status": "stream",
                "percent": current_percent,
                "message": msg_str,
                "content": new_token_text
            }

        current_progress_base += embedding_share

        if auto_complete:
            finish_count = 0
            if not sentence_end_chars:
                sentence_end_chars = self.sentence_end_chars

            while finish_count < max_finish_tokens:
                candidate_ids, logprobs, next_id = await self._get_step_data(generated_ids, is_invariant=True)
                valid_candidates = self._filter_candidates(generated_ids, candidate_ids, logprobs, 256, self.adg_thresholds)
                if not valid_candidates:
                    break
                if next_id not in valid_candidates:
                    next_id = valid_candidates[0]

                generated_ids.append(next_id)

                new_token_text = self.engine.decode([next_id])
                yield {
                    "status": "stream",
                    "percent": round(current_progress_base, 2),
                    "message": "Auto-completing...",
                    "content": new_token_text
                }

                tail_text = self.engine.decode(generated_ids[-3:])
                if tail_text.endswith(tuple(sentence_end_chars)):
                    break
                finish_count += 1

        final_output = self.engine.decode(generated_ids[prompt_len:])
        yield {"status": "finished", "result": final_output}


    async def extract_bits(self, stego_text: str, prompt: str, custom_header_length: int = 0) -> AsyncGenerator[dict, None]:
        full_text = prompt + stego_text
        full_ids = self.engine.encode(full_text)
        prompt_ids = self.engine.encode(prompt)
        prompt_len = len(prompt_ids)

        if full_ids[:prompt_len] != prompt_ids:
            raise ValueError("Prompt encoding mismatch.")

        generated_tokens = full_ids[prompt_len:]
        current_context = list(prompt_ids)
        recovered_bits = ""

        header_parsed = False
        header_len: Optional[int] = None
        payload_bit_len: Optional[int] = None

        adg_flag_parsed = False
        adg_thresholds = []

        total_tokens = len(generated_tokens)

        current_base_p = 0.0
        remaining_scale = 100.0
        profiling_cost_p = 15.0

        for i, target_token_id in enumerate(generated_tokens):
            relative_step = i / total_tokens
            yield {
                "status": "progress",
                "percent": round(current_base_p + (relative_step * remaining_scale), 2),
                "message": f"Extracting token {i+1}/{total_tokens}"
            }
            candidate_ids, logprobs, _ = await self._get_step_data(current_context)
            entropy = self._calc_entropy(logprobs)
            target_bits = self._get_dynamic_capacity(entropy, adg_thresholds)

            needed_count = 2 ** target_bits
            valid_candidates = self._filter_candidates(current_context, candidate_ids, logprobs, needed_count, adg_thresholds)

            actual_k = len(valid_candidates)
            if actual_k < 1:
                current_context.append(target_token_id)
                continue

            max_capacity = int(math.log2(actual_k))
            final_bits = min(target_bits, max_capacity)

            if final_bits > 0:
                num_options = 2 ** final_bits
                usable_candidates = valid_candidates[:num_options]

                if target_token_id in usable_candidates:
                    rank = usable_candidates.index(target_token_id)
                    bits = bin(rank)[2:].zfill(final_bits)
                    recovered_bits += bits

                    if not adg_flag_parsed and len(recovered_bits) >= 1:
                        if recovered_bits[0] == "1":
                            current_p_now = current_base_p + (relative_step * remaining_scale)
                            profile_start = current_p_now
                            profile_end = min(current_p_now + profiling_cost_p, 95.0)
                            current_base_p = profile_end
                            remaining_scale = 100.0 - profile_end

                            yield {"status": "progress", "percent": round(profile_start, 2), "message": "Syncing thresholds..."}
                            adg_thresholds = []
                            async for msg in self.suggest_thresholds(list(prompt_ids), is_embed=False, progress_range=(profile_start, profile_end)):
                                if msg["status"] == "progress":
                                    yield msg
                                elif msg["status"] == "return":
                                    adg_thresholds = msg["data"]
                        else:
                            adg_thresholds = self.adg_thresholds
                        adg_flag_parsed = True

                    len_type_idx = 1 + custom_header_length
                    min_bits_for_parsing = len_type_idx + 1

                    if adg_flag_parsed and not header_parsed and len(recovered_bits) >= min_bits_for_parsing:
                        len_type_flag = recovered_bits[len_type_idx]
                        if len_type_flag == "0":
                            if len(recovered_bits) >= len_type_idx + 9:
                                val_start = len_type_idx + 1
                                b_minus_1 = int(recovered_bits[val_start : val_start + 8], 2)
                                B = b_minus_1 + 1
                                payload_bit_len = B * 8
                                header_len = custom_header_length + 10
                                header_parsed = True
                        elif len_type_flag == "1":
                            if len(recovered_bits) >= len_type_idx + 33:
                                val_start = len_type_idx + 1
                                payload_bit_len = int(recovered_bits[val_start : val_start + 32], 2)
                                header_len = custom_header_length + 34
                                header_parsed = True
                        else:
                            raise ValueError("Invalid length header flag.")

                    if header_parsed and header_len is not None and payload_bit_len is not None:
                        if len(recovered_bits) >= header_len + payload_bit_len:
                            current_context.append(target_token_id)
                            break
                else:
                    raise ValueError(f"Sync Error at token #{len(current_context)}")

            current_context.append(target_token_id)

        if not header_parsed or header_len is None or payload_bit_len is None:
            raise ValueError("Insufficient data recovered for header.")
        if len(recovered_bits) < header_len + payload_bit_len:
            raise ValueError("Insufficient data recovered.")
        custom_header_extracted = recovered_bits[1 : 1 + custom_header_length]
        payload_bits = recovered_bits[header_len : header_len + payload_bit_len]
        if not payload_bits:
           raise ValueError("No payload bits recovered.")

        final_bytes = int(payload_bits, 2).to_bytes((len(payload_bits) + 7) // 8, byteorder='big')
        yield {"status": "finished", "result": final_bytes, "custom_header": custom_header_extracted}


    async def suggest_thresholds(self, generated_ids: List[int], sample_len: int = 64, is_embed: bool = True, progress_range: Tuple[float, float] = (0.0, 100.0)) -> AsyncGenerator[dict, None]:
        entropy_history = []
        temp_ids = generated_ids.copy()
        p_start, p_end = progress_range
        p_span = p_end - p_start
        for i in range(sample_len):
            msg_prefix = "Profiling (Embed)" if is_embed else "Profiling (Extract)"
            yield {
                "status": "progress",
                "percent": round(p_start + (i / sample_len) * p_span, 1),
                "message": f"{msg_prefix}: {i+1}/{sample_len}"
            }
            _, logprobs, next_id = await self._get_step_data(temp_ids)
            entropy = self._calc_entropy(logprobs)
            entropy_history.append(entropy)
            temp_ids.append(next_id)

        p_values = np.percentile(entropy_history, [10, 30, 50, 70, 85, 95])
        suggested = [
            (p_values[0], 0),
            (p_values[1], 1),
            (p_values[2], 2),
            (p_values[3], 3),
            (p_values[4], 4),
            (99.0, 5)
        ]
        yield {"status": "return", "data": suggested}


if __name__ == "__main__":
    async def main():
        MODEL_PATH = "/workspace/subtext/playground/Qwen3-4B-Instruct-2507"

        engine_args = AsyncEngineArgs(
            model=MODEL_PATH,
            enforce_eager=True,
            max_logprobs=256,
            max_model_len=35736,
            gpu_memory_utilization=0.8,
        )

        try:
            print(f"Initializing Executor: {MODEL_PATH} ...")
            await Executor.init(engine_args)

            stego = VLLMSteganography()
            await stego.attach()

            PROMPT = "请生成一个包含5000个汉字的科幻小说，不要生成无关的内容，也不要包含任何提示或标记。\n"
            SECRET_MSG = "詹姆斯·邦德是小说家伊恩·弗莱明"

            stego_suffix = ""
            print("\n[Start Generation]:")

            async for update in stego.embed_bits(PROMPT, SECRET_MSG.encode('utf-8'), True, True):
                if update["status"] == "progress":
                    print(f"\r\033[K[{update['percent']}%] {update['message']}", end="")
                elif update["status"] == "stream":
                    print(update["content"], end="", flush=True)
                elif update["status"] == "finished":
                    stego_suffix = update["result"]
                    print("\n\n[Generation Completed]")

            raw_recovered_bits = b""
            async for update in stego.extract_bits(stego_suffix, PROMPT):
                if update["status"] == "progress":
                    print(f"\r[{update['percent']}%] {update['message']}", end="")
                elif update["status"] == "finished":
                    raw_recovered_bits = update["result"]

            decoded_text = raw_recovered_bits.decode('utf-8', errors='ignore')
            if decoded_text == SECRET_MSG:
                print(f"SUCCESS: {decoded_text}")
            else:
                print(f"FAILED: {decoded_text}")

        finally:
            print("\nStopping Executor...")
            try:
                await Executor.stop()
            except:
                pass

    asyncio.run(main())