WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bicycle -m output/3DGS-Adp/mipnerf360/bicycle --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/flowers -m output/3DGS-Adp/mipnerf360/flowers --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/garden -m output/3DGS-Adp/mipnerf360/garden --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/stump -m output/3DGS-Adp/mipnerf360/stump --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/treehill -m output/3DGS-Adp/mipnerf360/treehill --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/room -m output/3DGS-Adp/mipnerf360/room --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/counter -m output/3DGS-Adp/mipnerf360/counter --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/kitchen -m output/3DGS-Adp/mipnerf360/kitchen --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/mipnerf360/bonsai -m output/3DGS-Adp/mipnerf360/bonsai --eval --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/truck -m output/3DGS-Adp/tandt/truck --eval --mult 0.7 --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/tandt/train -m output/3DGS-Adp/tandt/train --eval --mult 0.7 --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/playroom -m output/3DGS-Adp/db/playroom --eval --mult 0.7 --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 9 --num_cams 10
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=1 python train.py -s ./data/db/drjohnson -m output/3DGS-Adp/db/drjohnson --eval --mult 0.7 --densify_until_iter 9000 --iterations 24000 --use_adpsplit --max_child_K 19 --num_cams 20

CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/bicycle --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/flowers --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/garden --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/stump --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/treehill --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/room --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/counter --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/kitchen --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/mipnerf360/bonsai --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/tandt/truck --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/tandt/train --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/db/playroom --skip_train
CUDA_VISIBLE_DEVICES=1 python render.py -m output/3DGS-Adp/db/drjohnson --skip_train

CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/bicycle
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/flowers
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/garden
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/stump
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/treehill
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/room
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/counter
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/kitchen
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/mipnerf360/bonsai
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/tandt/truck
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/tandt/train
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/db/playroom
CUDA_VISIBLE_DEVICES=1 python metrics.py -m output/3DGS-Adp/db/drjohnson