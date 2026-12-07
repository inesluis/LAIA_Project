# Versionamento no MLflow e staging na VM3

**Guia da equipa · LAIA Project · Base de revisão `dev` em `1dd0213b`**

O treino regista uma versão. O deploy de staging escolhe a melhor versão elegível, testa a API e atualiza o alias `staging`. A equipa decide separadamente que versão pode ir para produção. O código está preparado para a mudança de VM. A instalação e os acessos entre máquinas ainda precisam de confirmação.

## 1. O que cada pessoa tem de saber

| Responsável | O que muda | O que precisa de confirmar |
|---|---|---|
| Treino | Mantêm-se os sete scripts e os modelos já registados. O deploy passa a consultar os resultados das runs. | Preservar nomes das métricas e parâmetros. Confirmar que as versões comparadas foram avaliadas nos mesmos voos. |
| Serving / API | A API recebe um URI numérico em staging. Os endpoints e a preparação de atributos mantêm-se. | Confirmar o esquema de entrada e as dependências do modelo escolhido. Manter a métrica `model_info`. |
| CI/CD | O deploy de staging passa da VM2 para a VM3. Há um botão para repetir a seleção depois de um treino local. | Configurar o ambiente GitHub `staging`, verificar o runner e confirmar que a imagem do commit existe no GHCR. |
| Monitorização | O Prometheus na VM1 passa a consultar a VM3 para staging. | Aplicar os alvos quando a alteração chegar a `main` e verificar os dois serviços antes de desligar o staging antigo. |
| Responsável pela produção | A promoção do modelo é manual. O deploy de código em `main` continua automático. | Aprovar uma versão, registar o URI anterior, atualizar o alias `champion` e configurar a versão aprovada na VM2 através do ambiente GitHub. |

## 2. Como os componentes se ligam

| Máquina | Label atual do runner | Serviços e endereço |
|---|---|---|
| VM1 | `tracking` | MLflow em `10.6.0.80:5000`, Prometheus e Grafana dos dois ambientes |
| VM2 | `model-serving` | API de produção em `10.17.0.196:8080`, volume `api-prod-data` |
| VM3 | `monitoring` | API de staging em `10.6.0.65:8001`, volume `api-staging-data` e estrutura de treino |

A label `monitoring` é o nome histórico do runner da VM3. O Prometheus e o Grafana correm na VM1. Os treinos podem continuar a correr nos computadores da equipa, desde que consigam registar as runs no MLflow da VM1.

1. O treino envia os parâmetros, métricas e modelo para o MLflow. O registo atribui um número à nova versão dentro do respetivo nome.
2. Após um push para `dev`, o workflow 01 testa o código, constrói a imagem da API, testa-a com o modelo de demonstração e publica-a no GitHub Container Registry (GHCR). Chama depois o workflow 02 para staging.
3. O runner da VM3 descarrega a imagem. A partir dessa imagem, o comando `python -m flight_delay.staging select` consulta o MLflow, escolhe uma versão e devolve um URI numérico. Esta operação não altera aliases.
4. Com a imagem e o URI anteriores já registados, o workflow arranca a API com o URI escolhido. A API carrega o modelo no arranque. O workflow verifica `/health`, faz duas previsões em `/classify` e confere em `/metrics` o URI que a API reporta.
5. Só depois dos testes, o comando `python -m flight_delay.staging confirm` atribui o alias `staging` à versão testada. O Prometheus recolhe métricas das duas APIs. O Grafana permite acompanhar os dois ambientes.

**O treino local, por si só, não dispara o deploy.** Para avaliar um treino sem fazer outro push, usar **Actions → Atualizar modelo de staging → Run workflow → dev**. O workflow 03 reutiliza a imagem publicada para esse commit e volta a executar o deploy. Mesmo que a versão escolhida seja a atual, o contentor é recriado. O botão requer que o workflow exista na branch predefinida. Até lá, a seleção já corre nos pushes de `dev` que passem o CI.

## 3. O que acontece aos modelos que já existem

Em `models:/xgboost_v1/3`, o nome `xgboost_v1` identifica a variante do pipeline. O último número identifica a terceira versão registada desse pipeline. `xgboost_v3/1` é outra família. Não é a versão 3 de `xgboost_v1`.

Os registos antigos mantêm os artefactos e as runs originais. Não há importação para outro nome, eliminação de versões ou necessidade de voltar a treinar um modelo que já tenha metadados válidos. O campo manual `candidate` e o mecanismo de promoção automática para produção da proposta anterior ficam de fora.

### Política implementada

- No primeiro deploy real, configurar uma referência numérica válida, por exemplo `models:/xgboost_v1/1`. Se já existir `@staging` nessa família, o alias tem prioridade sobre o número configurado. O alias `champion` não serve de referência automática.
- São consultadas as versões com número superior ao da referência, dentro do mesmo nome. Podem ter sido registadas antes deste PR. Não se escolhem automaticamente versões mais antigas ou de outras famílias.
- Só contam versões `READY`, com run associada, ativa e `FINISHED`. São necessários os parâmetros `dataset_version` e `test_rows` e as métricas `f1_macro` e `recall_severe_delay` entre 0 e 1. Os valores de `dataset_version` e `test_rows` têm de coincidir com os da referência.
- O F1 macro dá o mesmo peso às três classes. O recall de atrasos graves mede a fração dos voos com atraso grave que o modelo identifica. Uma candidata tem de melhorar pelo menos uma destas métricas sem piorar a outra.
- Entre as candidatas elegíveis, ganha o maior F1 macro. Em empate, ganha o maior recall. Se ambas as métricas forem iguais, fica a versão de menor número entre as empatadas. Um empate com a referência mantém a referência.
- Uma referência inválida interrompe a seleção antes da troca. Uma candidata com métricas ausentes ou incompatíveis é ignorada. Sem melhoria, mantém-se o modelo de referência. Na primeira instalação, a própria referência pode receber `@staging` depois dos testes.

### Exemplo ilustrativo

Todas as versões abaixo pertencem a `xgboost_v1` e têm avaliação comparável.

| Versão | F1 macro | Recall grave | Decisão |
|---|---:|---:|---|
| 1 | 0,60 | 0,40 | Referência atual |
| 2 | 0,65 | 0,38 | Excluída porque o recall desceu |
| 3 | 0,62 | 0,41 | Elegível |
| 4 | 0,62 | 0,44 | Escolhida pelo maior recall entre as empatadas em F1 |

Se a versão 4 falhar em `/classify`, o workflow tenta repor a versão anterior. Não experimenta a versão 3 na mesma execução. Uma versão incompatível que continue a ganhar pelas métricas pode voltar a ser escolhida no deploy seguinte. Investigar a incompatibilidade antes de repetir.

## 4. Impacto no treino

Os ficheiros `train_v1.py` a `train_v7.py`, os scripts de afinação, os pré-processamentos e o formato de registo existente ficam intactos. Os quatro campos usados na comparação já são registados pelos scripts do ZIP. Se algum nome mudar, a equipa deve atualizar em conjunto `scores()` e os testes de seleção.

Os valores de `dataset_version` e `test_rows` são verificações mínimas. Dois ficheiros com o mesmo nome e número de linhas podem conter voos diferentes. A equipa deve confirmar a janela temporal, o filtro de linhas e a definição das classes. Para garantir comparabilidade no futuro pode registar um identificador do conjunto de avaliação.

**Decisão metodológica pendente.** Os scripts usam resultados de `X_test`. Escolher versões repetidamente com estes resultados deixa de reservar esse período para um teste final independente. Para uma medição final imparcial, acordar uma janela de validação para seleção e reservar um período separado para o teste final. Esta alteração não cria outro conjunto de dados nem repete a avaliação.

## 5. Impacto no serving e na API

A pasta `src/flight_delay/serving/`, os contratos dos pedidos, as respostas, o SQLite e os Dockerfiles mantêm-se. O módulo novo fica em `src/flight_delay/staging.py`. A imagem da API já inclui `src/` e MLflow. O seletor é executado pelo deploy e não acrescenta consultas ao MLflow em cada previsão.

O código de `serving/features.py` prepara os atributos de v1. Outras variantes usam, por exemplo, histórico de atrasos ou atributos cíclicos. Para passar para outra família, confirmar a assinatura do modelo, a disponibilidade dos dados no momento da previsão e a ordem e tipos das colunas. Só depois alterar o nome em `MODEL_URI`. Verificar também se a família de destino já tem um alias `staging`, pois este tem prioridade.

| Dependência | API em `requirements-api.txt` | Treino Docker em `requirements.lock.txt` |
|---|---:|---:|
| pandas | 2.1.3 | 2.3.3 |
| scikit-learn | 1.5.2 | 1.9.1 |
| XGBoost | 2.1.4 | 3.2.0 |

Estas diferenças já existiam no ZIP e podem afetar o carregamento. Verificar o ambiente guardado com o artefacto no MLflow, sobretudo quando o treino foi local. Os testes HTTP detetam algumas incompatibilidades técnicas. Duas previsões válidas não comprovam a qualidade estatística nem garantem que todos os atributos estejam corretos.

O endpoint `/metrics` expõe o URI configurado. A verificação depende do formato `model_info{model_uri="models:/xgboost_v1/4"} 1.0`. Se houver alterações ao nome, às etiquetas ou ao formato da métrica, atualizar também o passo de confirmação. O URI reportado não é uma verificação criptográfica do artefacto.

## 6. Workflows, ficheiros e consequências do merge

| Evento | O que acontece |
|---|---|
| PR para `dev` ou `main` | O workflow 01 corre lint, testes e build com smoke test nos runners do GitHub. O PR não publica a imagem nem faz deploy nas VMs. |
| Merge ou push para `dev` | O 01 publica a imagem após os testes. O 02 seleciona e testa o modelo na VM3. Pode alterar `@staging`. |
| Workflow 03 manual em `dev` | Chama o 02 apenas para staging. Não treina, não constrói uma nova imagem e não altera `champion`. |
| Merge ou push para `main` | O 01 e o 02 atualizam o código de produção com o `MODEL_URI` de produção. O 04 aplica alterações de monitorização abrangidas pelos seus filtros. |
| Execução manual do workflow 04 em `main` | Recria os serviços de monitorização da VM1 com a configuração de `main`. Mantém os volumes do Prometheus e do Grafana. |

O CI manual do workflow 01 continua sem fazer deploy. O workflow 02 é reutilizável e mantém uma execução de deploy por ambiente de cada vez.

**Atenção ao primeiro merge em `main`.** O código de produção pode ser novamente publicado ao mesmo tempo que se atualizam os alvos. Verificar antes o `MODEL_URI` de produção. Se a referência apontar para `@staging`, o novo workflow bloqueia o deploy de produção.

| Ficheiro no PR | Alteração |
|---|---|
| `.github/workflows/01_continuous_integration.yml` | Apenas comentários com a localização dos deploys. |
| `.github/workflows/02_continuous_deployment.yml` | Escolha de runner, seleção e confirmação em staging, proteção contra `@staging` em produção, tratamento de falhas antes da troca e limpeza de imagens limitada à VM2. |
| `.github/workflows/03_staging.yml` | Novo botão para repetir o deploy de staging em `dev`. |
| `src/flight_delay/staging.py` | Consulta paginada do registo, leitura das runs, comparação e confirmação do alias. |
| `tests/unit/test_staging.py` | Sete testes unitários sem dependência da VM1. |
| `deploy/prometheus/targets.yml` | Alvo de staging alterado de `10.17.0.196:8001` para `10.6.0.65:8001`. |
| `docs/decisions/monitorizacao.md` | Localização de staging atualizada. |
| `docs/decisions/promocao_modelos.md` | Este documento. |

## 7. O que falta confirmar e decidir

### Antes de fazer merge em dev

- [ ] **Infraestrutura** — confirmar o runner `monitoring` na VM3, com Docker, Bash, Python 3, curl e acesso ao GHCR. Verificar que um contentor da VM3 consegue aceder ao MLflow e aos artefactos da VM1.
- [ ] **Treino e serving** — escolher o URI numérico inicial de uma versão real já registada e compatível. Consultar o alias `staging` existente, se houver. Rever a run e as versões das dependências.
- [ ] **CI/CD** — em **Settings → Environments → staging**, definir `MLFLOW_TRACKING_URI=http://10.6.0.80:5000` e `MODEL_URI=models:/xgboost_v1/1`, substituindo o exemplo pela referência escolhida. Na primeira instalação sem URI, a API pode arrancar com o modelo de demonstração, sem atribuir alias. Confirmar que não ficou em `dummy`.
- [ ] **Equipa** — ratificar a regra de melhoria sem regressão e a prioridade do F1. Decidir se é necessária uma melhoria mínima. Atualmente qualquer melhoria estrita numa métrica é suficiente, desde que a outra se mantenha ou suba.

### Depois do merge em dev e antes de desativar o staging antigo

- [ ] **Serving** — confirmar o resultado do 02, o alias no MLflow e o URI da API na VM3. Confirmar que a API da VM2 mantém a versão anterior de produção.
- [ ] **Monitorização** — confirmar que a VM1 alcança `10.6.0.65:8001`. Depois de a alteração chegar a `main` e o 04 concluir, verificar os dois alvos em `http://127.0.0.1:9090/targets` na VM1 e os dois ambientes no Grafana. Até esse momento o painel pode continuar a mostrar o staging antigo.
- [ ] **Infraestrutura** — decidir se é preciso conservar ou migrar o histórico do SQLite de staging. O volume `api-staging-data` da VM3 é local. O deploy não copia nem apaga o volume da VM2. Desativar o antigo `api-staging` só depois de validar a VM3 e a monitorização. Preservar `api-prod` e `api-prod-data`.
- [ ] **Equipa** — definir quem aprova produção, onde se regista a decisão e que evidência se exige além dos testes automáticos. O workflow não verifica uma aprovação humana registada no GitHub nem exige que o URI de produção tenha passado por staging.

### Verificações rápidas a partir de um PC com acesso à rede das VMs

```powershell
curl.exe -fsS http://10.6.0.80:5000/health
curl.exe -fsS http://10.6.0.65:8001/health
curl.exe -fsS http://10.6.0.65:8001/metrics | Select-String '^model_info'
curl.exe -fsS http://10.17.0.196:8080/metrics | Select-String '^model_info'
```

## 8. Como promover manualmente e como recuperar

1. Registar o URI atual da VM2, a versão candidata, o commit da imagem, as métricas e a pessoa que aprovou. Confirmar que o URI de staging corresponde à versão revista, mesmo que entretanto tenha havido outro treino.
2. Em **MLflow → Models → nome do modelo → versão aprovada**, atribuir manualmente `champion`. O código só escreve `staging`. Um alias pertence a um nome de modelo e pode coexistir com outro alias na mesma versão.
3. Em **Settings → Environments → production**, configurar `MODEL_URI` com o URI numérico aprovado e verificar `MLFLOW_TRACKING_URI`. O número fixo evita trocar inadvertidamente de versão no próximo arranque. O alias e a variável são independentes e devem ser mantidos alinhados pela equipa.
4. Fazer o deploy de produção pelo fluxo habitual de `main`. Alterar o alias ou a variável não reinicia uma API já em execução. Confirmar `/health`, `/classify` e `/metrics` da VM2.
5. Se a equipa decidir regressar à versão anterior, repor o URI anterior e o alias correspondente e voltar a fazer deploy. Confirmar o resultado na API.

**Falhas em staging.** Uma falha de seleção ocorre antes de parar o serviço. Após o início da troca, se o arranque, os testes ou a confirmação falharem, o workflow tenta recriar o contentor com a imagem, o URI e o volume anteriores. No primeiro deploy sem versão anterior remove o contentor que falhou. Há uma possível interrupção durante a troca. O Docker e o MLflow não são atualizados numa única transação. Se houver um erro de rede durante a confirmação, comparar o alias real com `/metrics` antes de repetir.

## 9. Testes e limites da verificação

Os sete testes unitários cobrem primeira seleção e confirmação separadas, empate e regressão, prioridade do alias existente, melhoria só no recall, runs e métricas inválidas, paginação e desempate, e rejeição de referências inválidas. Com o ambiente do projeto preparado, executar `python -m pytest tests/unit/test_staging.py -q` e depois a suite completa com `python -m pytest`.

A preparação da entrega incluiu os sete testes sem servidor externo e uma simulação dos passos Bash com HTTP local, Docker e MLflow simulados. Falta executar o CI completo no GitHub e validar os modelos reais, o acesso entre VMs, a carga da VM3 e o rollback num ambiente controlado.
