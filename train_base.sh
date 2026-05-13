WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bicycle -m output/3DGS/mipnerf360/bicycle --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/flowers -m output/3DGS/mipnerf360/flowers --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/garden -m output/3DGS/mipnerf360/garden --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/stump -m output/3DGS/mipnerf360/stump --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/treehill -m output/3DGS/mipnerf360/treehill --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/room -m output/3DGS/mipnerf360/room --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/counter -m output/3DGS/mipnerf360/counter --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/kitchen -m output/3DGS/mipnerf360/kitchen --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bonsai -m output/3DGS/mipnerf360/bonsai --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/truck -m output/3DGS/tandt/truck --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/train -m output/3DGS/tandt/train --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/playroom -m output/3DGS/db/playroom --eval
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/drjohnson -m output/3DGS/db/drjohnson --eval

CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/bicycle --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/flowers --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/garden --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/stump --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/treehill --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/room --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/counter --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/kitchen --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/mipnerf360/bonsai --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/tandt/truck --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/tandt/train --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/db/playroom --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS/db/drjohnson --skip_train

CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/bicycle
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/flowers
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/garden
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/stump
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/treehill
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/room
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/counter
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/kitchen
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/mipnerf360/bonsai
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/tandt/truck
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/tandt/train
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/db/playroom
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS/db/drjohnson