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
from vllm.engine.arg_utils import AsyncEngineArgs
from llmc.executor import Executor
from llmc.encoder import encode_text
from llmc.decoder import decode_text


class CompressionLayer:
    def __init__(self):
        pass

    async def compress(self, secret_text: str, threshold: int = 256, chunk_size: int = 4096) -> bytes:
        final_bytes = b""
        async for kind, val in encode_text(secret_text, threshold=threshold, chunk_size=chunk_size):
            if kind == "result":
                final_bytes = val
                break
        return final_bytes

    async def decompress(self, compressed_bytes: bytes, threshold: int = 256, chunk_size: int = 4096) -> str:
        final_text = ""
        async for kind, val in decode_text(compressed_bytes, threshold=threshold, chunk_size=chunk_size):
            if kind == "result":
                final_text = val
                break
        return final_text



if __name__ == "__main__":
    async def main():
        # 1. 配置 vLLM 引擎参数
        model_path = "/workspace/subtext/playground/Qwen3-4B-Instruct-2507"

        engine_args = AsyncEngineArgs(
            model=model_path,
            enforce_eager=True,
            max_logprobs=256,
            max_model_len=88592,
            gpu_memory_utilization=0.9,
        )

        print("正在初始化 LLM 引擎...")
        # 2. 全局初始化 Executor
        # CompressionLayer 依赖这个步骤，否则 encode_text 无法获取模型推理结果
        await Executor.init(engine_args)

        try:
            # 3. 实例化你的类
            layer = CompressionLayer()

            # 4. 准备测试数据
            original_text = "詹姆斯·邦德是小说家伊恩·弗莱明1953年创作的虚构角色。至今他已在27部电影中由多位男演员扮演，顺序分别是肖恩·康纳利、大卫·尼文、乔治·拉兹比、罗杰·摩尔、蒂莫西·道尔顿、皮尔斯·布鲁斯南和丹尼尔·克雷格。所有电影的总计票房达到78亿美元，在所有的系列电影中名列第5位。这一系列也已经6次获奥斯卡金像奖肯定，多部电影的主题曲获得了奥斯卡最佳原创歌曲奖提名。1982年，制片人艾伯特·布洛克里在第54届奥斯卡颁奖典礼上获得了欧文·G·托尔伯格纪念奖。"
            print(f"原文: {original_text}")

            # 5. 执行压缩 (Compress)
            print("正在压缩...")
            compressed_data = await layer.compress(original_text)
            print(f"压缩后数据 (Hex): {compressed_data.hex()}")

            # 6. 执行解压 (Decompress)
            print("正在解压...")
            recovered_text = await layer.decompress(compressed_data)
            print(f"还原文本: {recovered_text}")

            # 验证
            assert original_text == recovered_text, "还原失败！文本不匹配。"
            print("验证成功！")

            #大小
            print(f"原文大小: {len(original_text.encode('utf-8'))} bytes")
            print(f"压缩后大小: {len(compressed_data)} bytes")
            # 空间节省率
            savings = (1 - len(compressed_data) / len(original_text.encode('utf-8'))) * 100
            print(f"空间节省率: {savings:.2f}%")

        finally:
            # 7. 无论成功与否，都要关闭引擎释放显存
            print("正在关闭引擎...")
            try:
                await Executor.stop()
            except RuntimeError:
                pass

    asyncio.run(main())