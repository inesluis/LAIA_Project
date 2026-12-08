# Contadores da API, no formato do Prometheus (lidos em GET /metrics).
# Só contagens: nunca dados de voos. Voltam a zero quando o container reinicia,
# e o Prometheus sabe lidar com isso (increase/rate).

from prometheus_client import Counter, Gauge, Histogram

# só os endpoints do prof: /health e /metrics são chamados a toda a hora
TRACKED_PATHS = ("/classify", "/labels")
CLASSES = ("on_time", "moderate_delay", "severe_delay")

REQUESTS = Counter("api_requests_total", "Pedidos recebidos", ["endpoint", "status"])
LATENCY = Histogram(
    "api_request_seconds", "Tempo de resposta em segundos", ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30),  # o professor desiste aos 30 s
)
PREDICTIONS = Counter("flights_predicted_total", "Voos previstos, por classe", ["mode", "prediction"])
LABELS = Counter("flights_labelled_total", "Resultados reais recebidos, por classe", ["mode", "label"])
STORAGE_ERRORS = Counter("storage_errors_total", "Falhas a guardar no volume")
MODEL_INFO = Gauge("model_info", "Modelo carregado (valor sempre 1)", ["model_uri"])

# começar em 0: sem isto, o increase() do Prometheus perde o primeiro valor de cada série
# (e o alerta de erros não via o primeiro 500)
for _path in TRACKED_PATHS:
    for _status in ("200", "422", "500"):
        REQUESTS.labels(_path, _status)
for _mode in ("live", "sandbox"):
    for _class in CLASSES:
        PREDICTIONS.labels(_mode, _class)
        LABELS.labels(_mode, _class)


def count_classes(counter, mode, classes):
    for name in CLASSES:
        counter.labels(mode or "unknown", name).inc(classes.count(name))
