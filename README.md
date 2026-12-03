# QMeL: Quantum Metric Learning for Network Intrusion Detection

Does training the quantum **feature map** with Quantum Metric Learning (Lloyd et al. 2020) before a
Variational Quantum Classifier improve binary attack detection (Mirai vs benign) on CIC-IoT-2023?

* Start with the learning guide: [`docs/QMEL_GUIDE.md`](docs/QMEL_GUIDE.md)
* Toy example: `python tutorials/01_qmel_toy_1qubit.py`
* Smoke test: `python experiments/run_mirai_qmel.py --synthetic --seeds 0`
* Real data: `python experiments/run_mirai_qmel.py --csv-dir /path/to/CICIoT2023/CSV --max-files 10 --seeds 0 1 2 3 4`

```bash
pip install -r requirements.txt
```
