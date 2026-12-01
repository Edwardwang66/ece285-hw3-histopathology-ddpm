# ECE 285 HW3 · Histopathology DDPM

The [two-page report](run/ECE285_HW3_Report.pdf) contains the loss curve and a comparison of real and generated tissue patches. The final model trained for 16 epochs and scored FID 342.61 and Inception Score 1.164 on 1,036 generated images. The [trained checkpoint](run/checkpoint.pt), [sample grid](run/generated.png), and [measured scores](run/metrics.json) are included.

Run the commands from this directory. The implementation accepts the original Kaggle ZIP or a folder containing the Histopathology collection. The other five image categories are ignored.

## Run the experiment

Install PyTorch and torchvision for the available hardware, then install the remaining dependencies. The versions used in the CPU experiment are in requirements.txt. On a CUDA machine, check that torch.cuda.is_available() is true before starting training.

```sh
python -m pip install -r requirements.txt
python prepare.py /path/to/data-final.zip
python train.py --width 16 --steps 32 --batch-size 32 --epochs 16 --out reproduction
python evaluate.py --run reproduction
python report.py --run reproduction
```

The same preparation command accepts a directory, for example the Histopathology folder of the Kaggle dataset mounted in a notebook. A new preparation run needs a new output directory or an existing prepared split can be reused. The source dataset is at https://www.kaggle.com/datasets/rushilprajapati/data-final.

Training uses all training images each epoch, saves checkpoint.pt in the selected run directory after each epoch and selects CUDA, MPS, or CPU automatically. To continue an interrupted run, repeat the training command above with `--resume`. The checkpoint contains model weights, EMA weights, optimizer state, training settings, split fingerprint and loss history.

Evaluation uses all held-out images and the same number of generated images. It requires torchvision Inception-v3 weights, which download on first use if absent. It writes generated.png and metrics.json in the selected run directory. The image split is deterministic and image-level. Preprocessed exact duplicates are removed before the split. Patient-level independence is unknown.

Report generation requires the Tectonic LaTeX compiler. It uses the measured losses, generated examples and evaluation results to create ECE285_HW3_Report.pdf in the selected run directory and checks the two-page limit. The report includes a side-by-side comparison of the first 36 held-out and generated images.
