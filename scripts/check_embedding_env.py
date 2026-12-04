
import torch
import sentence_transformers

print("PyTorch 版本：", torch.__version__)
print("Sentence Transformers 版本：", sentence_transformers.__version__)

print("CUDA 是否可用：", torch.cuda.is_available())

print("Embedding 环境检查完成！")
