# Promoção de modelos de atraso de voos

O processo aceita versões já registadas no MLflow da VM1. Um operador indica o nome do modelo, a versão candidata e a versão de referência. Os números pertencem ao mesmo modelo registado. Por exemplo, `xgboost_v1/2` e `xgboost_v2/2` pertencem a registos diferentes. Para começar com o ZIP, a API já prepara os campos da família `xgboost_v1`.

## Configuração da equipa

| Ambiente GitHub | Runner Linux com Docker | Variáveis do environment |
|---|---|---|
| staging | VM3 com as labels `self-hosted` e `model-staging` | `MLFLOW_TRACKING_URI`, `MODEL_URI` e `PROMOTION_VALIDATION_FILE` |
| production | VM2 com as labels `self-hosted` e `model-serving` | `MLFLOW_TRACKING_URI` e `MODEL_URI` |

`MLFLOW_TRACKING_URI` é o endereço do servidor na VM1, acessível dos contentores de ambas as VMs. Em cada ambiente, `MODEL_URI` identifica a família servida. Na primeira utilização pode apontar para a versão real já registada, por exemplo `models:/xgboost_v1/1`. Nos deploys de código posteriores, o workflow procura primeiro o alias do ambiente nessa família e fixa o número da versão antes de iniciar a API. Os aliases são `staging` na VM3 e `champion` na VM2.

`PROMOTION_VALIDATION_FILE` é o caminho absoluto, no host Docker da VM3, de um ficheiro JSONL legível pelo runner. Usem voos reais já rotulados, das três classes, de uma janela temporal reservada para validação. Excluam esses voos do treino dos modelos comparados e preservem o teste final. O ficheiro tem uma linha por voo. `flight` contém os campos BTS pré-partida do pedido à API e `label` contém a classe observada. Exemplo do formato de uma linha:

```json
{"flight":{"FL_DATE":"2023-06-15","OP_UNIQUE_CARRIER":"AA","ORIGIN":"JFK","DEST":"LAX","CRS_DEP_TIME":830,"CRS_ARR_TIME":1145,"CRS_ELAPSED_TIME":375,"DISTANCE":2475},"label":"moderate_delay"}
```

O exemplo ilustra a estrutura. Na avaliação, incluam os campos BTS disponíveis que alimentam o modelo (calendário, identificadores dos aeroportos e outros). Usem o mesmo conjunto representativo para as duas versões. O resumo guarda o SHA-256 do ficheiro e o número de voos avaliados. O ficheiro de validação é disponibilizado pela equipa na VM3.

## Executar uma promoção

1. Integrar os workflows segundo o processo da equipa e aguardar pelo CI da revisão de `main` pretendida. A imagem da API com o SHA dessa revisão tem de estar publicada no GHCR.
2. Em **Actions → Promoção de modelos → Run workflow**, selecionar `main`, indicar o nome, a candidata e a referência. A referência é a versão efetivamente servida na VM2. Na primeira instalação sem produção, indicar o baseline acordado. Para identificar a versão de um contentor já em produção, consultar apenas o URI do modelo com `docker exec api-prod printenv MODEL_URI`. Se um contentor antigo arrancou com um alias móvel, confirmar pelo registo do deploy a versão efetivamente carregada e migrar esse contentor para o URI numérico antes do primeiro rollback automático.
3. Na VM3, as duas versões recebem os mesmos voos, preparados pela mesma função que a API usa. A política exige F1 macro e recall da classe severe_delay iguais ou superiores aos da referência. Uma métrica inferior, um modelo incompatível ou uma resposta inválida interrompem a promoção.
4. A API de staging arranca com a candidata pelo seu número. Depois de o lote enviado a `/classify` passar, a versão recebe o alias `staging` e a tag `promotion.staging` com métricas, referência, hash dos dados e SHA da imagem.
5. Na VM2, o workflow confirma a referência atualmente servida e a evidência de staging. Só depois de o mesmo modelo e imagem passarem no teste da API de produção é atribuído o alias `champion`. Uma falha do novo serviço desencadeia rollback para a imagem e URI anteriores. Uma validação falhada antes da troca preserva o serviço anterior.
6. Consultar **Models → nome do modelo** no MLflow e o resumo dos jobs em Actions para demonstrar a promoção. Publicar apenas a branch permite à equipa rever o código antes da integração.

Os scripts de treino existentes já registam versões. O workflow de promoção tem início manual com a versão escolhida. O deploy de código em pushes para dev e main continua a usar o workflow 02 em cada ambiente.
