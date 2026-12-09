"""在登录节点上把训练/评测要用的模型全部下载到 HF_HOME，计算节点上就可以离线 (HF_HUB_OFFLINE=1) 运行。

用法: python scripts/prefetch_models.py
"""
import os

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this repository
PROJ = os.environ.get("PROJ", ROOT)  # data, models and outputs (default: this repository)
ASSETS = os.path.join(PROJ, "assets")  # 非 HF 格式的权重 (HPS / ImageReward) 放这里

SNAPSHOTS = {
    # SD1.5 原仓库 runwayml/stable-diffusion-v1-5 已删除，这是官方迁移后的地址；只拉 diffusers 格式的 fp32 权重
    "stable-diffusion-v1-5/stable-diffusion-v1-5": [
        "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
        # train.py 结束时 StableDiffusionPipeline.from_pretrained 会加载 safety_checker，离线时必须已缓存
        "safety_checker/config.json", "safety_checker/model.safetensors",
    ],
    # Diffusion-DPO 官方发布的 SD1.5 DPO 模型（论文 Table 2 的 DPO 基线）
    "mhdang/dpo-sd1.5-text2image-v1": ["unet/*"],
    # 打分模型
    "yuvalkirstain/PickScore_v1": ["*.json", "*.txt", "*.safetensors"],
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": ["*.json", "*.txt", "open_clip_pytorch_model.bin"],
    "openai/clip-vit-large-patch14": ["*.json", "*.txt", "model.safetensors"],
    "bert-base-uncased": ["config.json", "tokenizer*.json", "vocab.txt"],  # ImageReward 的 BLIP 文本端
    # SDXL experiments (from the team's prefetch_sdxl.py): base model, fp16-fix VAE, public DPO-SDXL baseline
    "stabilityai/stable-diffusion-xl-base-1.0": [
        "model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
        "text_encoder/config.json", "text_encoder/model.safetensors",
        "text_encoder_2/config.json", "text_encoder_2/model.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    ],
    "madebyollin/sdxl-vae-fp16-fix": ["config.json", "diffusion_pytorch_model.safetensors"],
    "mhdang/dpo-sdxl-text2image-v1": ["unet/config.json", "unet/diffusion_pytorch_model.safetensors"],
}

for repo, patterns in SNAPSHOTS.items():
    print(f"==> {repo}", flush=True)
    snapshot_download(repo, allow_patterns=patterns, max_workers=2)

os.makedirs(ASSETS, exist_ok=True)
for repo, fname in [("xswu/HPSv2", "HPS_v2_compressed.pt"),
                    ("THUDM/ImageReward", "ImageReward.pt"),
                    ("THUDM/ImageReward", "med_config.json")]:
    print(f"==> {repo}/{fname}", flush=True)
    hf_hub_download(repo, fname, local_dir=ASSETS, local_dir_use_symlinks=False)

print("PREFETCH COMPLETE")
