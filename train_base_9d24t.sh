WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bicycle -m output/3DGS-9d24t/mipnerf360/bicycle --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/flowers -m output/3DGS-9d24t/mipnerf360/flowers --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/garden -m output/3DGS-9d24t/mipnerf360/garden --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/stump -m output/3DGS-9d24t/mipnerf360/stump --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/treehill -m output/3DGS-9d24t/mipnerf360/treehill --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/room -m output/3DGS-9d24t/mipnerf360/room --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/counter -m output/3DGS-9d24t/mipnerf360/counter --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/kitchen -m output/3DGS-9d24t/mipnerf360/kitchen --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bonsai -m output/3DGS-9d24t/mipnerf360/bonsai --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/truck -m output/3DGS-9d24t/tandt/truck --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/train -m output/3DGS-9d24t/tandt/train --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/playroom -m output/3DGS-9d24t/db/playroom --eval --densify_until_iter 9000 --iterations 24000
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/drjohnson -m output/3DGS-9d24t/db/drjohnson --eval --densify_until_iter 9000 --iterations 24000

CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/bicycle --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/flowers --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/garden --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/stump --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/treehill --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/room --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/counter --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/kitchen --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/mipnerf360/bonsai --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/tandt/truck --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/tandt/train --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/db/playroom --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-9d24t/db/drjohnson --skip_train

CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/bicycle
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/flowers
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/garden
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/stump
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/treehill
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/room
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/counter
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/kitchen
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/mipnerf360/bonsai
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/tandt/truck
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/tandt/train
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/db/playroom
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-9d24t/db/drjohnson
