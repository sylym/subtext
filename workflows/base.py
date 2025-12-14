# Copyright (c) 2025 The SubText Project Contributors
# SubText is licensed under Mulan PubL v2.
# You can use this software according to the terms and conditions of the Mulan PubL v2.
# You may obtain a copy of Mulan PubL v2 at:
#          http://license.coscl.org.cn/MulanPubL-2.0
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PubL v2 for more details.

import asyncio
import logging
import re
import time
from typing import AsyncGenerator, Dict, Any, Optional, List, Union

from llmc.executor import Executor
from vllm import AsyncEngineArgs
from layer.compression import CompressionLayer
from layer.security import SecurityLayer
from layer.stego import VLLMSteganography

logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - [%(name)s] - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)

class StegoProcessor:
    def __init__(self, model_path: str, max_model_len: int = 88592, gpu_memory_utilization: float = 0.9):
        """
        初始化隐写处理类
        :param model_path: 大语言模型路径
        :param max_model_len: 模型最大支持的上下文长度
        :param gpu_memory_utilization: GPU 内存利用率
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.engine_args = AsyncEngineArgs(
            model=model_path,
            enforce_eager=True,
            max_logprobs=256,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.comp = CompressionLayer()
        self.security = SecurityLayer()
        self.stego = VLLMSteganography()
        self._is_running = False

    async def start(self):
        """显式启动引擎和挂载组件"""
        if self._is_running:
            self.logger.warning("Executor 已经在运行中。")
            return

        self.logger.info("正在初始化 LLM 引擎...")
        await Executor.init(self.engine_args)
        await self.stego.attach()
        self._is_running = True
        self.logger.info("引擎初始化完成，准备就绪。")

    async def stop(self):
        """显式停止引擎并释放资源"""
        if not self._is_running:
            return

        self.logger.info("正在停止引擎...")
        try:
            await Executor.stop()
            self._is_running = False
            self.logger.info("引擎已停止。")
        except Exception as e:
            self.logger.error(f"停止引擎时发生意外错误: {e}")

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop()
        if exc_type:
            self.logger.error(f"在上下文管理器中捕获到异常: {exc_val}")
            return False

    async def _run_encode_step(self, secret: Union[str, bytes], prompt: str, stage_name: str, base_percent: float, scale: float, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """
        私有辅助方法：统一处理编码步骤的流式输出和进度计算
        """
        async for update in self.encode(secret, prompt, **kwargs):
            if update["status"] == "finished":
                yield {"status": "internal_step_done", "result": update["result"]}
            else:
                current_percent = round(base_percent + (update.get("percent", 0) * scale), 2)
                response = {
                    "status": update["status"],
                    "percent": current_percent,
                    "message": update["message"],
                    "stage": stage_name
                }
                if "content" in update:
                    response["content"] = update["content"]
                yield response

    def _build_task_prompt(self, input_text: str, is_single_sentence: bool = False, min_char_length: int = 30) -> str:
        """
        构造完整的任务提示词 (Prompt Construction)
        """
        requirements = [
            "1. 严格续写：必须从【输入文本】的最后一个字符直接续写，不可重新改写已给文本。"
        ]
        next_num = 2
        if is_single_sentence:
            constraint_desc = "2. 单句输出：生成的【输出文本】必须为单句，不得包含多个句子"
            next_num += 1
            if min_char_length > 0:
                constraint_desc += f"，且这个句子必须长于{min_char_length}个字符，短于{min_char_length + 60}个字符。"
            requirements.append(constraint_desc)
        requirements.append(str(next_num) + ". 格式要求：\n   - 严禁输出文本与输入文本内容重复。\n   - 严禁任何引导语（例如“好的，续写如下：”）。\n   - 严禁用Markdown代码块包裹输出。")
        req_str = "\n".join(requirements)
        full_prompt = f"""根据【输入文本】，从最后一个字符开始，继续生成【输出文本】。

任务要求：
{req_str}

【输入文本】
{input_text}

【输出文本】
"""
        return full_prompt

    async def encode(self, secret_text: Union[str, bytes], cover_prompt: str, password: Optional[str] = None, auto_adg_thresholds: bool = True, auto_complete: bool = True, max_finish_tokens: int = 64, sentence_end_chars: Optional[List[str]] = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        编码过程：压缩 -> 加密 -> 嵌入
        :param secret_text: 需要隐藏的原始文本，可以是字符串或字节流
        :param cover_prompt: 用于生成掩护文本的提示词
        :param password: 用于加密的密码,如果为 None 或空字符串，则不进行加密
        :param auto_adg_thresholds: 是否自动调整 ADG 阈值，如果为 False，则使用默认阈值
        :param auto_complete: 是否启用自动补全功能，以提高生成文本的连贯性
        :param max_finish_tokens: 在自动补全模式下，允许的最大补全长度
        :param sentence_end_chars: 自定义句子结束字符列表，默认为 None，表示使用内置默认值

        :return: dict: 包含进度信息的字典 {"status": "progress"|"finished", "percent": float, "message": str, ...}
        """
        if not self._is_running:
            raise RuntimeError("StegoProcessor 未启动。请先调用 start() 或使用 'async with' 上下文。")

        start_time = time.time()
        self.logger.info("开始执行编码任务。")
        yield {"status": "progress", "percent": 0.0, "message": "Starting compression...", "stage": "preprocess"}

        try:
            is_binary = isinstance(secret_text, bytes)
            if is_binary:
                raw_bytes = secret_text
            else:
                raw_bytes = secret_text.encode('utf-8')
            raw_len = len(raw_bytes)

            # 1. 压缩
            self.logger.info("Step 1/3: 执行压缩...")
            if not is_binary:
                compressed_data = await self.comp.compress(secret_text)
            else:
                compressed_data = secret_text
            comp_len = len(compressed_data)

            if comp_len < raw_len:
                payload_data = compressed_data
                is_compressed = "1"
                savings = (1 - comp_len / raw_len) * 100
                self.logger.info(f"原始比特流长度: {raw_len} bits，压缩后长度: {comp_len} bits，节省: {savings:.2f}%")
                yield {"status": "progress", "percent": 5.0, "message": f"Compressed (Savings: {savings:.1f}%)", "stage": "preprocess"}
            else:
                payload_data = raw_bytes
                is_compressed = "0"
                self.logger.info("压缩无效，使用原始数据。")
                yield {"status": "progress", "percent": 5.0, "message": "Compression skipped", "stage": "preprocess"}

            # 2. 安全层处理
            self.logger.info("Step 2/3: 执行加密与混淆...")
            if password:
                encrypted_bytes = self.security.process_pipeline(payload_data, password)
            else:
                encrypted_bytes = payload_data
                self.logger.info("加密层已禁用，跳过加密与混淆步骤。")
            self.logger.info(f"待嵌入比特流长度: {len(encrypted_bytes)} bits")
            yield {"status": "progress", "percent": 10.0, "message": "Encrypted. Starting embedding...", "stage": "preprocess"}

            # 3. 隐写嵌入
            self.logger.info("Step 3/3: 正在生成掩护文本并嵌入数据...")
            stego_suffix = ""
            async for update in self.stego.embed_bits(cover_prompt, encrypted_bytes, auto_adg_thresholds=auto_adg_thresholds, auto_complete=auto_complete, custom_header_bits=is_compressed, max_finish_tokens=max_finish_tokens, sentence_end_chars=sentence_end_chars):
                current_percent = round(10.0 + (update.get("percent", 0) * 0.9), 2)
                if update["status"] == "progress":
                    yield {
                        "status": "progress",
                        "percent": current_percent,
                        "message": update["message"],
                        "stage": "embedding"
                    }

                elif update["status"] == "stream":
                    yield {
                        "status": "stream",
                        "percent": current_percent,
                        "message": update["message"],
                        "content": update["content"],
                        "stage": "embedding"
                    }

                elif update["status"] == "finished":
                    stego_suffix = update["result"]

            elapsed = time.time() - start_time
            self.logger.info(f"编码任务完成。生成文本长度: {len(stego_suffix)} 字符。总耗时: {elapsed:.2f}s")
            yield {"status": "finished", "result": stego_suffix}

        except Exception as e:
            self.logger.error(f"编码过程中发生错误: {str(e)}")
            raise e

    async def decode(self, stego_text: str, cover_prompt: str, password: Optional[str] = None, raw_return: bool = False) -> AsyncGenerator[Dict[str, Any], None]:
        """
        解码过程：提取 -> 解密 -> 解压
        :param stego_text: 包含隐藏信息的文本
        :param cover_prompt: 生成该文本时使用的提示词
        :param password: 用于解密的密码,如果为 None 或空字符串，则不进行解密
        :param raw_return: 如果为 True，则返回原始字节流，否则返回解码后的字符串
        :return: dict: 进度或结果
        """
        if not self._is_running:
            raise RuntimeError("StegoProcessor 未启动。请先调用 start() 或使用 'async with' 上下文。")

        start_time = time.time()
        self.logger.info(f"开始执行解码任务。输入文本长度: {len(stego_text)} 字符")
        yield {"status": "progress", "percent": 0.0, "message": "Starting extraction...", "stage": "extraction"}

        try:
            # 1. 提取
            self.logger.info("Step 1/3: 从文本中提取比特流...")
            raw_recovered_bits = b""
            is_compressed_flag = ""

            async for update in self.stego.extract_bits(stego_text, cover_prompt, custom_header_length=1):
                if update["status"] == "progress":
                    yield {
                        "status": "progress",
                        "percent": round(update["percent"] * 0.9, 2),
                        "message": update["message"],
                        "stage": "extraction"
                    }
                elif update["status"] == "finished":
                    raw_recovered_bits = update["result"]
                    is_compressed_flag = update["custom_header"]

            yield {"status": "progress", "percent": 90.0, "message": "Extraction done. Decrypting...", "stage": "postprocess"}

            # 2. 解密
            self.logger.info("Step 2/3: 执行解密与逆向混淆...")
            if password:
                decrypted = self.security.reverse_pipeline(raw_recovered_bits, password)
            else:
                decrypted = raw_recovered_bits
                self.logger.info("解密层已禁用，跳过解密与逆向混淆步骤。")
            yield {"status": "progress", "percent": 95.0, "message": "Decrypted. Decompressing...", "stage": "postprocess"}

            # 3. 解压
            if is_compressed_flag == "1":
                self.logger.info("Step 3/3: 检测到压缩标记，正在解压...")
                recovered_text = await self.comp.decompress(decrypted)
            else:
                self.logger.info("Step 3/3: 检测到非压缩标记，直接解码...")
                if raw_return:
                    recovered_text = decrypted
                else:
                    recovered_text = decrypted.decode('utf-8')

            elapsed = time.time() - start_time
            self.logger.info(f"解码任务完成。总耗时: {elapsed:.2f}s")
            yield {"status": "finished", "result": recovered_text}

        except Exception as e:
            self.logger.error(f"解码过程中发生错误: {str(e)}")
            raise e

    async def encode_prompt(self, secret_text: str, cover_prompt: str, password: Optional[str] = None, auto_adg_thresholds: bool = True, auto_complete: bool = True) -> AsyncGenerator[Dict[str, Any], None]:
        """
        链式隐写编码 (基于字数索引版)：
        结构：[Text A] + [Text B] + [Text C]
        Text C 存储的是 len(Text B) 的数值
        """
        try:
            # --- Step 1: 嵌入原始秘密文本 (Text A) ---
            stego_suffix_a = ""
            async for update in self._run_encode_step(
                    secret=secret_text,
                    prompt=cover_prompt,
                    stage_name="encode secret (Text A)",
                    base_percent=0.0, scale=0.5,
                    password=password, auto_adg_thresholds=auto_adg_thresholds, auto_complete=True
            ):
                if update["status"] == "internal_step_done":
                    stego_suffix_a = update["result"]
                else:
                    yield update

            # --- Step 2: 嵌入 Cover Prompt (Text B) ---
            prompt_for_step2 = self._build_task_prompt(stego_suffix_a)
            stego_suffix_b = ""

            async for update in self._run_encode_step(
                    secret=cover_prompt,
                    prompt=prompt_for_step2,
                    stage_name="encode cover prompt (Text B)",
                    base_percent=50.0, scale=0.4,
                    password=None, auto_adg_thresholds=auto_adg_thresholds,
                    auto_complete=True, max_finish_tokens=256, sentence_end_chars=['. ', '? ', '! ', '。', '？', '！', '……', '… ']
            ):
                if update["status"] == "internal_step_done":
                    stego_suffix_b = update["result"]
                else:
                    yield update

            # 仅替换结尾标点符号，确保是句号结尾
            cn_end_chars = ['。', '？', '！', '……']
            en_end_chars = ['. ', '? ', '! ', '… ']

            found_punctuation = False
            for char in sorted(cn_end_chars, key=len, reverse=True):
                if stego_suffix_b.endswith(char):
                    stego_suffix_b = stego_suffix_b[:-len(char)] + "。"
                    found_punctuation = True
                    break

            if not found_punctuation:
                for char in sorted(en_end_chars, key=len, reverse=True):
                    if stego_suffix_b.endswith(char):
                        stego_suffix_b = stego_suffix_b[:-len(char)] + ". "
                        found_punctuation = True
                        break

            if not found_punctuation and len(stego_suffix_b) > 0:
                if bool(re.search(r'[\u4e00-\u9fff]', stego_suffix_b)):
                    stego_suffix_b += "。"
                else:
                    stego_suffix_b += ". "

            # --- Step 3: 嵌入长度索引 (Text C) ---
            secret_index = len(stego_suffix_b)
            if secret_index > 65535:
                raise ValueError(f"Text B 长度过大 ({secret_index} 字符)，无法用 2 字节存储长度索引。请缩短 Cover Prompt。")
            secret_index_byte = secret_index.to_bytes(2, byteorder='big')
            prompt_for_step3 = self._build_task_prompt(stego_suffix_a + stego_suffix_b, is_single_sentence=True)
            stego_suffix_c = ""

            async for update in self._run_encode_step(
                    secret=secret_index_byte,
                    prompt=prompt_for_step3,
                    stage_name="encode index (Text C)",
                    base_percent=90.0, scale=0.1,
                    password=None, auto_adg_thresholds=True, auto_complete=auto_complete
            ):
                if update["status"] == "internal_step_done":
                    stego_suffix_c = update["result"]
                else:
                    yield update

            # stego_suffix_c 必须是单句
            if bool(re.search(r'[\u4e00-\u9fff]', stego_suffix_b)):
                target_end_char = "。"
            else:
                target_end_char = ". "
            if stego_suffix_c.count(target_end_char) == 0 or (stego_suffix_c.count(target_end_char) == 1 and stego_suffix_c.endswith(target_end_char)):
                final_result = stego_suffix_a + stego_suffix_b + stego_suffix_c
                yield {"status": "finished", "result": final_result}
            else:
                raise ValueError("生成的索引层 (Text C) 为多句，违反格式要求。")

        except Exception as e:
            self.logger.error(f"Encode Prompt 流程出错: {e}")
            raise e

    async def decode_prompt(self, stego_text: str, password: Optional[str] = None) -> AsyncGenerator[Dict[str, Any], None]:
        """
        链式隐写解码 (基于字数索引版)：
        1. 剥离最后一句 -> Text C (Index)。
        2. 解码 Text C -> 得到 len(Text B)。
        3. 对剩余文本切片 -> 分离 Text A 和 Text B。
        """
        # 1. 剥离 Text C (最后一句)
        separators = ["。", ". "]
        split_index = -1
        delimiter_len = 0
        for sep in separators:
            idx = stego_text.rfind(sep)
            if idx != -1 and (idx + len(sep) >= len(stego_text)):
                idx = stego_text.rfind(sep, 0, idx)
            if idx > split_index:
                split_index = idx
                delimiter_len = len(sep)

        if split_index == -1:
            self.logger.error("文本结构错误：无法定位 Text B 与 Text C 的分隔符。")
            raise ValueError("无法分离索引层：未找到有效的分隔符（。或 . ）。")

        context_combined = stego_text[:split_index + delimiter_len]
        text_c_full = stego_text[split_index + delimiter_len:]

        if not text_c_full:
            raise ValueError("解析错误：索引层 (Text C) 为空。")

        try:
            # --- Step 1: 解码 Text C (获取 len_b) ---
            prompt_for_c = self._build_task_prompt(context_combined, is_single_sentence=True)
            recovered_len_byte = b""

            async for update in self.decode(text_c_full, prompt_for_c, password=None, raw_return=True):
                if update["status"] == "finished":
                    recovered_len_byte = update["result"]
                elif update["status"] == "progress":
                    yield {"status": "progress", "percent": update["percent"] * 0.1, "message": "Decoding length index...", "stage": "decode_index"}

            try:
                length_b = int.from_bytes(recovered_len_byte, byteorder='big')
            except ValueError:
                raise ValueError(f"解码出的长度索引无效，无法转换为整数。")

            self.logger.info(f"解析得到索引: Text B 长度为 {length_b} 字符。")

            if length_b >= len(context_combined):
                raise ValueError(f"索引长度 ({length_b}) 超过了剩余文本总长度 ({len(context_combined)})。")

            # --- Step 2: 切片分离 Text A 和 Text B ---
            text_b_full = context_combined[-length_b:]
            text_a_full = context_combined[:-length_b]

            # --- Step 3: 解码 Text B (获取 Cover Prompt) ---
            prompt_for_b = self._build_task_prompt(text_a_full)
            recovered_cover_prompt = ""

            async for update in self.decode(text_b_full, prompt_for_b, password=None):
                if update["status"] == "finished":
                    recovered_cover_prompt = update["result"]
                elif update["status"] == "progress":
                    yield {"status": "progress", "percent": 10.0 + update["percent"] * 0.4, "message": "Recovering original prompt...", "stage": "decode_prompt"}

            self.logger.info(f"还原 Cover Prompt 成功: {recovered_cover_prompt[:30]}...")

            # --- Step 4: 解码 Text A (获取 Secret Text) ---
            final_secret = ""
            async for update in self.decode(text_a_full, recovered_cover_prompt, password=password):
                if update["status"] == "finished":
                    final_secret = update["result"]
                elif update["status"] == "progress":
                    yield {"status": "progress", "percent": 50.0 + update["percent"] * 0.5, "message": update["message"], "stage": "decode_secret"}

            yield {"status": "finished", "result": final_secret}

        except Exception as e:
            self.logger.error(f"Decode Prompt 流程出错: {e}")
            raise e

if __name__ == "__main__":
    async def main():
        model_path = "/workspace/subtext/playground/Qwen3-4B-Instruct-2507"
        pwd = "my-super-secret-password"


        async with StegoProcessor(model_path) as processor:
            original_text = "詹姆斯·邦德是小说家伊恩·弗莱明1953年创作的虚构角色。至今他已在27部电影中由多位男演员扮演..."
            PROMPT = "请生成一个包含5000个汉字的纯文本，主题是“人工智能与艺术创作”的讨论，不要生成与主题无关的内容，也不要包含任何提示或标记。\n"

            print("\n========== ENCODING ==========")
            generated_content = ""
            has_started_streaming = False

            async for update in processor.encode_prompt(original_text, PROMPT, pwd):
                if update["status"] == "progress":
                    if not has_started_streaming:
                        print(f"\r\033[K[Encode Preprocess] {update['percent']:.1f}% - {update['message']}", end="")

                elif update["status"] == "stream":
                    if not has_started_streaming:
                        has_started_streaming = True
                        print("\n\n[Start Streaming Generation]:\n")
                    print(update["content"], end="", flush=True)

                elif update["status"] == "finished":
                    generated_content = update["result"]
                    print("\n[Encode] Success!")

            print(f"\nStego Text: {generated_content}")

            print("\n========== DECODING ==========")
            recovered_text = ""
            async for update in processor.decode_prompt(generated_content, pwd):
                if update["status"] == "progress":
                    print(f"\r\033[K[Decode] {update['percent']:.1f}% - {update['message']}", end="")
                elif update["status"] == "finished":
                    recovered_text = update["result"]
                    print("\n[Decode] Success!")

            if original_text != recovered_text:
                raise ValueError("THE ORIGINAL AND RECOVERED TEXTS DO NOT MATCH!")

    asyncio.run(main())