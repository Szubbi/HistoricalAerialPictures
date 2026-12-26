import torch

from ultralytics import YOLO
from ray import tune

def main():
    model = YOLO('/net/tscratch/people/plgpiotrszubert/data/historical_aerial/yolo26n-seg.pt')
    torch.backends.cudnn.benchmark = True

    # Search space
    space = {
        # Learning rate / schedule
        "lr0": tune.loguniform(1e-5, 5e-3),
        "lrf": tune.uniform(0.05, 0.6),

        # Regularization / optimizer dynamics
        "weight_decay": tune.loguniform(1e-6, 5e-3),
        "momentum": tune.uniform(0.80, 0.97),

        # Warmup
        "warmup_epochs": tune.uniform(0.0, 3.0),

        # Loss weights (optional)
        "box": tune.uniform(2.0, 12.0),
        "cls": tune.uniform(0.1, 2.0),
        "dfl": tune.uniform(0.5, 6.0),
    }

    # Wszytko co związane z augmentacją zamrażam na zero
    no_aug = dict(
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.0,
        mosaic=0.0, mixup=0.0,
    )

    # tuning
    result_grid = model.tune(
        # przywracamy poprzednie podejście
        resume=True,

        task="segment",
        data='/net/tscratch/people/plgpiotrszubert/data/historical_aerial/HPO_BW/YOLO_BW_HPO_Dataset.yaml',    
        use_ray=True,
        space=space,                     
        iterations=200,              

        # Normal training args:
        batch=64,
        epochs=15,
        imgsz=640,
        gpu_per_trial=1,
        device=0,
        amp=True,
        project="/net/tscratch/people/plgpiotrszubert/logs/002_HPO_BW_Yolo26",
        name="ray_tune_hpo_yolo26n-seg_no_aug_BW_200",

        # zamrożenie augmentacji
        **no_aug)

    # 5) Get best config (Ray ResultGrid API)
    best = result_grid.get_best_result()
    print("\nBest trial config:\n", best.config)
    print("\nBest metrics:\n", best.metrics)

if __name__ == '__main__':

    # Check if CUDA (GPU) is available
    if torch.cuda.is_available():
        print("GPU is available for training.")
        print(f"Using device: {torch.cuda.get_device_name(0)}")
    else:
        print("❌ GPU is not available. Training will use CPU.")

    import ray

    # initialize ray to make sure it use GPU 
    ray.init(
        num_cpus=16,
        num_gpus=1,
        _temp_dir="/tmp/ray"
    )

    main()





