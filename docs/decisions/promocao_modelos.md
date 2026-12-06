# Como uma versão chega à produção

Base de integração: branch `dev`, commit `675773cf6198b131d037dd4cfc7bdf589a500b85`. A integração individual acrescenta a política de promoção e liga a versão aprovada à API que cada VM serve.

## Como funcionava o projeto enviado

1. **Treino.** Os scripts em `src/flight_delay/training/` leem dados históricos em Parquet, preparam as variáveis e treinam pipelines com XGBoost. Enviam parâmetros, métricas e o pipeline para o MLflow. No `dev` original, as variantes registavam-se com nomes diferentes, como `xgboost_v1` e `xgboost_v2`. Uma versão registada ainda precisava de ser escolhida para a API.
2. **API.** Quando o contentor arranca, `src/flight_delay/serving/model_loader.py` lê `MODEL_URI` e carrega o modelo uma vez. O leaderboard envia voos pré-partida a `POST /classify`. A API devolve uma classe por voo. Mais tarde, `POST /labels` recebe os resultados observados. O SQLite permite juntar previsão e resultado pelo identificador do pedido e pela posição do voo.
3. **Automação.** O workflow 01 testava o código e a imagem Docker. Num push para `dev` ou `main`, publicava a imagem e chamava o workflow 02 para arrancar a API. Os dois ambientes usavam o runner `model-serving` da VM2, em portas diferentes. O servidor MLflow arrancava por Docker Compose. O `dev` já expunha `/metrics` com contadores de pedidos, tempos de resposta e identificação do modelo. As pastas de configuração de Prometheus e Grafana continham apenas marcadores.
4. **O que faltava.** O URI configurado selecionava o modelo do contentor. Faltava ligar o resultado de uma validação à versão escolhida e mostrar no registo qual tinha sido aceite em cada ambiente.

## Registo e identidade

Os treinos `train_v1.py`, `train_v2.py` e `train_v3.py` registam as novas versões em **flight-delay**, no MLflow da VM1. O número da versão identifica um artefacto. A variante do treino e a versão do pré-processamento continuam registadas na run. Cada treino imprime o URI numérico e regista-o na tag `registered_model_uri`. A equipa pode passá-lo ao workflow de promoção. É possível treinar e registar várias candidatas antes de escolher uma para promoção.

Uma versão existente, como `models:/xgboost_v1/1`, pode ser candidata ou referência. Se for candidata, o job de staging cria em `flight-delay` uma versão que aponta para o artefacto da run original, com a tag `promotion.origin`. Voltar a escolher a mesma origem reutiliza a versão adotada. Assim se consegue demonstrar o percurso com um modelo já treinado.

## Preparação nas VMs

| Máquina | Configuração |
|---|---|
| VM1 | Runner `tracking`. No desenho da equipa, esta VM aloja o MLflow, o Prometheus e o Grafana. O serviço de monitorização da equipa deve recolher as métricas da VM2 e da VM3. O MLflow é acessível aos contentores das duas VMs. No projeto, o endereço configurado é `http://10.6.0.80:5000`. |
| VM3 | Runner Linux com Docker e as labels `self-hosted` e `monitoring`. O treino e a API de staging ficam na VM3. O deploy da API publica a porta 8001. É possível iniciar o treino pelos scripts ou pelos Composes de treino existentes. A API expõe métricas e o fluxo de deploy dispensa a persistência de pedidos em staging. |
| VM2 | Runner Linux com Docker e as labels `self-hosted` e `model-serving`. A API de produção usa a porta 8080 e guarda previsões e resultados reais em `/data/monitoring.db`, no volume existente `api-prod-data`. |

O workflow 02 seleciona a VM3 pela label já existente `monitoring` e a VM2 por `model-serving`. O runner `tracking` aloja-se na VM1, onde o MLflow é iniciado por Docker Compose. Se o antigo `api-staging` ainda corre na VM2, a mudança do destino do deploy deixa esse contentor na VM2. Na migração, confirmar primeiro a resposta de `/health` e o URI em `/metrics` na VM3, atualizar o alvo de staging do Prometheus e só depois desativar o antigo serviço de staging na VM2. O volume de produção continua a chamar-se `api-prod-data`.

Nos environments GitHub `staging` e `production`, definir `MLFLOW_TRACKING_URI` para a VM1. A variável `MODEL_URI` pode continuar a apontar para o modelo existente no primeiro deploy, por exemplo `models:/xgboost_v1/1`. Depois de uma promoção, os deploys normais preferem a versão assinalada com o alias do ambiente. Em staging, um deploy só de código ainda admite o dummy no arranque inicial sem modelo configurado. Uma promoção exige versões reais. Num contentor antigo que tenha arrancado com um alias móvel, confirmar pelo registo do deploy o número carregado e migrá-lo para um URI numérico antes de iniciar uma promoção.

## Política baseada nas métricas do MLflow

Na VM3, `scripts/promote_model.py` consulta a versão numérica de cada modelo com `get_model_version` e usa o respetivo `run_id` para obter a execução através de `get_run`. Os três scripts de treino já registam as duas métricas usadas na decisão. A promoção consulta esses valores diretamente no MLflow e dispensa ficheiros de voos no runner.

| Métrica | Critério |
|---|---|
| `f1_macro` | Valor da candidata igual ou superior ao da referência. |
| `recall_severe_delay` | Valor da candidata igual ou superior ao da referência. |

As versões têm de estar em `READY` e as execuções em `FINISHED`. Uma execução ausente, uma métrica em falta ou um valor fora do intervalo de 0 a 1, incluindo NaN ou infinito, interrompem a promoção antes da troca do contentor. A tag `promotion.staging` regista os identificadores das execuções, as métricas e os parâmetros `dataset_version` e `test_rows`, quando disponíveis, além da imagem e do commit.

**Comparabilidade.** Os três scripts usam o mesmo critério temporal e calculam as métricas sobre `X_test`. A v1 e a v2 usam ficheiros Parquet distintos. Uma diferença de ficheiro ou contagem de linhas gera um aviso no Actions e permite continuar. A equipa deve confirmar que os voos, as classes e o período são comparáveis. Duas contagens iguais podem incluir voos diferentes.

O código de treino chama aos últimos seis meses de 2023 “teste cego final”. Ao usar repetidamente esses resultados para escolher versões, esse período passa a servir para seleção de modelos. Se for necessário preservar um teste cego, reservem outro período para a seleção e registem as mesmas métricas de validação no MLflow.

## Promover no GitHub

1. Abrir **Actions → CI → Run workflow** e escolher a branch. A imagem Docker para o SHA dessa branch tem de ter sido publicada pelo CI de um push. Escolher `dev` para testar na VM3. Escolher `main` para voltar a validar na VM3 e só depois avançar para a VM2. O workflow manual deve estar disponível na branch predefinida do repositório para o botão do GitHub reconhecer a definição; para estas entradas na interface, integrar também a definição de CI atualizada nessa branch.
2. Em `candidate`, introduzir o URI numérico do modelo proposto. Em `reference`, introduzir o URI numérico que a VM2 serve atualmente. Sem uma instalação anterior, usar um baseline registado e documentar essa escolha. Com ambos os campos vazios, a execução manual continua a fazer o CI habitual.
3. Na VM3, o workflow compara as métricas já registadas de ambas as versões. Uma regressão em qualquer dos critérios interrompe a execução.
4. A API de staging arranca com o URI numérico da candidata. O workflow verifica `/health`, um lote em `/classify` e o URI exposto em `model_info` por `/metrics`. Estes testes verificam se a API serve a versão prevista e devolve classes válidas. Só depois atribui o alias `staging` e grava a tag `promotion.staging`.
5. Em `main`, a VM2 recebe o URI numérico devolvido pelo job da VM3. Confirma a evidência de staging, a identidade da imagem e a referência em produção antes de substituir o contentor. O alias `champion` muda após os testes de produção. Se o novo serviço falhar, o CD tenta recuperar a imagem e o URI anteriores. As operações de promoção estão serializadas pelo workflow e o deploy usa um bloqueio por ambiente.
6. Para demonstrar o resultado, abrir **Models → flight-delay** no MLflow e o resumo dos jobs em Actions. Confirmar também `model_info` no endpoint da VM2. O URI numérico passa para a API e fica associado às previsões individuais no SQLite.

**Exemplo ilustrativo.** A produção serve `models:/xgboost_v1/1` e um treino produziu `models:/flight-delay/4`. Introduzir esses valores em `reference` e `candidate`. Se a versão 4 passar em `dev`, recebe `staging`. Para a colocar em produção, executar em `main` com a referência que a VM2 ainda está a servir. Depois do sucesso, `champion` e o `model_info` da VM2 identificam a versão 4.

A primeira demonstração pode usar a variante v1 já servida pelo projeto. A função `build_features` da API implementa as entradas de v1. O pré-processamento de v2 acrescenta atributos de histórico dos voos e o de v3 acrescenta também variáveis cíclicas. Os scripts de treino permitem criar candidatas com estas variantes. Para as servir, a equipa terá de disponibilizar na inferência as mesmas entradas que os modelos esperam. O arranque e o pedido de teste em staging podem revelar incompatibilidades com a API antes da passagem à produção.

## Ficheiros para acompanhar a execução

| Ficheiro | Responsabilidade |
|---|---|
| `.github/workflows/01_continuous_integration.yml` | CI habitual, entrega de código em pushes e entrada manual para a promoção. |
| `.github/workflows/03_model_promotion.yml` | Ordem staging → produção e reutilização do URI devolvido por staging. |
| `.github/workflows/02_continuous_deployment.yml` | Runner, imagem, contentor, testes de API e rollback por ambiente. |
| `scripts/promote_model.py` | Consulta das runs, comparação das métricas e gestão de aliases no MLflow. |
| `scripts/registry.sh` | Execução do cliente de promoção na imagem da API, com as dependências do modelo. |
| `src/flight_delay/serving/prediction.py` | Preparação das entradas e conversão das classificações do endpoint `/classify`. |
