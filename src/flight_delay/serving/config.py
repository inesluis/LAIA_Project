# Configuração do serviço, lida de variáveis de ambiente 
import os

# O deploy passa uma versão numérica, por exemplo models:/flight-delay/2.
# Vazio usa o dummy no desenvolvimento e nos testes.
MODEL_URI = os.getenv("MODEL_URI", "")
DATA_DIR = os.getenv("DATA_DIR", "/data")
