$ErrorActionPreference = "Stop"

python -c "import platform, torch; assert torch.cuda.is_available(); print('Python', platform.python_version()); print('PyTorch', torch.__version__); print('GPU', torch.cuda.get_device_name(0)); print('CUDA', torch.version.cuda)"
python -c "import ultralytics; print('Ultralytics', ultralytics.__version__)"
python -m pytest tests/unit -q
python -m pytest tests/integration -q --seg-weights $env:PERIOVIS_SEG_WEIGHTS
python -m pytest tests/smoke/test_cuda.py tests/smoke/test_amp.py tests/smoke/test_deterministic_eval.py -q
