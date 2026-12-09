# Onde corre a monitorização

## Decisão

O Prometheus e o Grafana correm na **VM1**, ao lado do MLflow.

| VM | O que corre |
|---|---|
| VM1 (`10.6.0.80`) | MLflow e monitorização |
| VM2 (`10.17.0.196`) | API de produção |
| VM3 (`10.6.0.65`) | API de staging e estrutura do treino |

O enunciado descreve um mínimo de duas VMs, com a monitorização na de deploy. Dispondo de três, optámos por a separar dos ambientes vigiados.

## Como é instalada

Automaticamente, pelo workflow `.github/workflows/04_monitoring.yml`, no runner `tracking` da VM1: corre quando entram no `main` alterações à monitorização, ou manualmente no separador Actions. A password do Grafana vem do secret `GRAFANA_PASSWORD`.

### Exportador de qualidade e drift

Corre na **VM2** (contentor `api-exporter`, porta 9101), porque lê o `monitoring.db` do volume da API de produção. É arrancado pelo workflow `.github/workflows/02_continuous_deployment.yml` em cada deploy de produção, com a mesma imagem da API (`python -m flight_delay.monitoring.exporter`). De 5 em 5 minutos calcula o macro-F1 (global, por companhia e por origem) e o PSI das entradas (hora de partida, distância, companhia e origem, face aos dois primeiros dias de produção), além do F1 dos últimos 7 dias, da referência «responder sempre on_time» e da parte das previsões de há 12 a 36 h ainda sem label; o Prometheus da VM1 vai buscar os valores.

## Razões

1. A monitorização fica fora das máquinas onde correm as APIs: uma falha da VM2 ou da VM3 continua a gerar alertas.
2. A produção, que responde ao leaderboard, não partilha memória nem disco com a monitorização.
3. Há uma única instalação e um único painel, com os ambientes separados pela etiqueta `env`.
4. A VM1 já tem Docker e o repositório. A 5/12 tinha 2,0 GB de memória disponível e 11 GB de disco livre, e chegava à API de produção.

## Desvantagens

| Desvantagem | Como a tratamos |
|---|---|
| Partilha recursos com o MLflow | Limite de 512 MB de memória por contentor e de 2 GB nos dados do Prometheus; medir após a instalação |
| Se a VM1 falhar, perdem-se o MLflow e a monitorização | Risco aceite. As APIs já arrancadas continuam a responder, mas não conseguem reiniciar sem o MLflow |
| Não segue a sugestão do professor de vigiar cada ambiente na sua VM | Justificada pelas razões acima e pelos recursos limitados |
| A VM3, prevista para monitorização, fica com o staging e o treino | O treino corre nos computadores da equipa, como combinado com o professor; na VM3 fica a estrutura |

## Plano alternativo

Se a monitorização prejudicar o MLflow, passa para a VM3 com os mesmos ficheiros.

## Como validar depois de instalar

- `docker stats`: a VM1 mantém cerca de 1 GB de memória disponível.
- O MLflow continua a responder e a API carrega o modelo.
- `df -h /`: o disco cresce devagar.
- No Prometheus, os alvos aparecem como `UP`.
