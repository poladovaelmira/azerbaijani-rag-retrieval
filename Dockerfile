# CPU image: BM25, fusion, evaluation, tests.
# Dense models (GPU) were run on Colab; their runs are in results/runs.
FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY tests/ tests/
COPY evaluate.py analysis_plan.md README.md ./
COPY results/ results/
COPY qhuman/ qhuman/
# data/ is not included (dataset licence CC BY-NC); mount it at run time.
CMD ["sh", "-c", "python tests/test_metrics.py && python tests/test_normalize.py && echo all tests passed"]
