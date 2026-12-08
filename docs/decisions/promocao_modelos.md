# Staging automático de V1 a V7 e produção manual

**Guia da equipa · LAIA Project**

Um treino local regista o modelo e as métricas na VM1. O GitHub Actions consulta periodicamente o MLflow e compara as sete variantes. Se houver melhoria e a API aceitar o modelo, a VM3 passa a servi-lo. A produção na VM2 continua dependente da decisão da equipa.

## 1. O que muda para cada colega

| Área | Impacto |
|---|---|
| Treino | Manter os sete scripts, os nomes do registo e os resultados já gravados. Não são necessários tokens GitHub nos computadores que treinam. |
| Serving | A imagem da API testa cada candidata num contentor temporário. Se faltar uma coluna, o seletor tenta outra candidata. Os ficheiros da API e os endpoints mantêm-se. |
| CI/CD | O 01 continua a publicar o código depois dos testes. O 02 faz o deploy. O 03 passa a chamar o 02 automaticamente e só substitui o modelo se houver melhoria compatível. |
| Monitorização | A VM1 deve alcançar a VM3 na porta 8001. O workflow 04 instala a configuração de monitorização em `main`. |
| Produção | A aprovação, o alias `champion` e a escolha do URI de produção continuam a cargo da equipa. |

## 2. Onde corre cada componente

| Máquina | Label atual do runner | Serviços e endereço |
|---|---|---|
| VM1 | `tracking` | MLflow em `10.6.0.80:5000`, Prometheus e Grafana dos dois ambientes |
| VM2 | `model-serving` | API de produção em `10.17.0.196:8080`, volume `api-prod-data` |
| VM3 | `monitoring` | API de staging em `10.6.0.65:8001`, volume `api-staging-data` e estrutura de treino |

A label `monitoring` é o nome histórico do runner da VM3. O Prometheus e o Grafana correm na VM1. Os treinos podem continuar a correr nos computadores da equipa, desde que consigam registar as runs no MLflow da VM1.

### Quando acontece a atualização

- **Primeira instalação.** Em GitHub → Settings → Environments → staging, definir `MLFLOW_TRACKING_URI=http://10.6.0.80:5000` e um `MODEL_URI` numérico válido, por exemplo `models:/xgboost_v1/1`. Confirmar a versão real no MLflow. Um push para `dev` instala a imagem atualizada na VM3. Sem referência inicial, o deploy de código ainda permite o modelo de demonstração. A execução periódica precisa de uma referência real.
- **Atualização automática.** O workflow 03 tem um agendamento para os minutos 07, 22, 37 e 52 de cada hora. O treino pode terminar em qualquer computador. Na próxima execução, o runner consulta o MLflow sem um novo push nem intervenção do colega. Pode haver atrasos no GitHub Actions. Não existe uma ligação direta entre o fim do treino e o início do job.
- **Ativação.** O ficheiro 03 e o 02 que ele chama têm de chegar à branch predefinida do GitHub. Se for `main`, ter apenas o merge em `dev` ainda não ativa o agendamento. É necessário que o ambiente `staging` permita a execução a partir da branch predefinida sem aprovação manual. Confirmar também que o runner `monitoring` está online e que a imagem instalada pelo CI já contém os comandos `rank`, `probe` e `confirm`.
- **Execução antecipada.** Em Actions → Atualizar modelo de staging → Run workflow, selecionar `dev`. O botão serve para testar ou antecipar uma verificação.
- **Separação do código e do modelo.** Uma atualização periódica usa o ID da imagem do contentor `api-staging` na VM3. Mesmo que o agendamento seja executado a partir de `main`, não instala a imagem de produção. Sem melhoria compatível, a API continua a correr sem reinício. Num push para `dev`, a imagem de código é nova, por isso a API é atualizada mesmo que continue a servir o mesmo modelo.

[Documentação do agendamento do GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

```mermaid
flowchart TD
    T["Treino V1 a V7"] --> M["Registo no MLflow da VM1"]
    R["03 · Agendamento"] --> D["02 · Verificação na VM3"]
    C["01 · Push para dev"] --> D
    M --> D
    D --> Q{"Há melhoria comparável?"}
    Q -->|Sim| P["Testar candidata num contentor temporário"]
    P --> V{"A API consegue prever?"}
    V -->|Não| N{"Há outra candidata?"}
    N -->|Sim| P
    N -->|Não| A["Manter o modelo atual"]
    Q -->|Não| A
    V -->|Sim| S["Arrancar e testar a API em staging"]
    S -->|Sucesso| G["Atribuir staging no MLflow"]
    S -->|Falha| B["Tentar rollback"]
```

## 3. Seleção entre variantes

O nome do script identifica uma variante de treino. O MLflow mantém um contador de versões próprio em cada nome. Assim, `models:/xgboost_v7/1` pode superar `models:/xgboost_v1/8`. O número 1 numa família e o número 8 noutra não indicam qual é o melhor modelo.

### Como o código decide

1. **`registry()`** consulta todas as páginas de versões de `xgboost_v1` até `xgboost_v7`. Inclui modelos já existentes e preserva os seus artefactos. O código não precisa de importar os modelos para outro registo.
2. **`rank()`** usa primeiro o URI numérico em serviço na VM3. Na primeira instalação consulta o alias `staging` existente ou, na sua ausência, o URI inicial. Uma divergência entre o serviço e o alias ou vários aliases de staging interrompem a atualização. Conferir o URI em `/metrics` e corrigir os aliases na VM1 antes de repetir.
3. **`scores()`** procura a run associada. A versão tem de estar em `READY` e a run ativa e `FINISHED`. O seletor usa `f1_macro` e `recall_severe_delay` no intervalo de 0 a 1. Uma referência inválida bloqueia a troca. As candidatas com resultados incompletos são ignoradas.
4. **`comparable()`** exige o mesmo `test_rows`. Aceita o mesmo `dataset_version`. Para os dois ficheiros padrão do projeto, `dataset_completo.v1.parquet` e `dataset_completo.v2.parquet`, permite nomes diferentes se os totais reais por classe também coincidirem. Obtém esses totais somando as linhas de `confusion_matrix.json` em ambas as runs. Sem esse artefacto válido, ignora a comparação entre ficheiros diferentes.
5. Nenhuma das métricas pode descer e pelo menos uma tem de subir. O F1 macro dá igual peso às três classes. O recall grave indica a proporção dos atrasos graves identificados. A primeira prioridade entre as elegíveis é o F1 macro, a segunda o recall. Em igualdade entre candidatas melhores, desempata-se pelo nome e depois pelo número de versão. O empate com o modelo atual mantém o atual.
6. **`probe()`** abre a API num processo isolado com o modelo candidato. Usa o carregamento real de `app.py`, os schemas e a função de `/classify` com dois voos. Não publica uma porta nem monta o volume de dados. Se falhar, o workflow tenta a próxima candidata sem parar a API ativa.
7. Depois da troca, o 02 verifica por HTTP `/health`, `/classify` e o URI reportado em `/metrics`. Só então **`confirm()`** atribui `staging` à nova versão. Quando muda de família, remove o alias `staging` anterior. Não altera `champion`. Se falhar durante a troca efetiva do serviço, tenta o rollback e termina a execução.

### Exemplo fictício

| Modelo | F1 macro | Recall grave | Resultado |
|---|---:|---:|---|
| `xgboost_v1/8` | 0,60 | 0,40 | Em serviço |
| `xgboost_v2/4` | 0,70 | 0,36 | Excluído porque o recall piorou |
| `xgboost_v7/1` | 0,67 | 0,48 | Primeiro a testar. Falha se precisar de histórico que a API não calcula |
| `xgboost_v4/2` | 0,65 | 0,45 | Segunda opção. Só avança se passar os testes |
| `xgboost_v1/9` | 0,62 | 0,44 | Alternativa caso as anteriores falhem |

Se todas as candidatas falharem durante a verificação periódica, mantém-se V1/8. Um modelo incompatível pode voltar a ser testado no ciclo seguinte. A seleção é automática. A implementação das colunas históricas ou cíclicas em falta continua a depender da equipa de serving.

## 4. Impacto no treino e limites da comparação

Os ficheiros `train_v1.py` a `train_v7.py`, os scripts de afinação, os pré-processamentos e o formato de registo existente ficam intactos. Os quatro campos usados na comparação já são registados pelos scripts do ZIP. Se algum nome mudar, a equipa deve atualizar em conjunto `scores()` e os testes de seleção.

Os valores de `dataset_version` e `test_rows` são verificações mínimas. Dois ficheiros com o mesmo nome e número de linhas podem conter voos diferentes. A equipa deve confirmar a janela temporal, o filtro de linhas e a definição das classes. Para garantir comparabilidade no futuro pode registar um identificador do conjunto de avaliação.

**Decisão metodológica pendente.** Os scripts usam resultados de `X_test`. Escolher versões repetidamente com estes resultados deixa de reservar esse período para um teste final independente. Para uma medição final imparcial, acordar uma janela de validação para seleção e reservar um período separado para o teste final. Esta alteração não cria outro conjunto de dados nem repete a avaliação.

## 5. Impacto no serving e na API

A pasta `src/flight_delay/serving/`, os contratos dos pedidos, as respostas, o SQLite e os Dockerfiles mantêm-se. O módulo novo fica em `src/flight_delay/staging.py`. A imagem da API já inclui `src/` e MLflow. O seletor é executado pelo deploy e não acrescenta consultas ao MLflow em cada previsão.

O código de `serving/features.py` prepara os atributos de V1. Uma previsão bem-sucedida em dois exemplos confirma compatibilidade básica. Conferir também se os atributos disponíveis no momento da previsão têm o significado correto. Os testes não inventam informação histórica.

| Dependência | API em `requirements-api.txt` | Treino Docker em `requirements.lock.txt` |
|---|---:|---:|
| pandas | 2.1.3 | 2.3.3 |
| scikit-learn | 1.5.2 | 1.9.1 |
| XGBoost | 2.1.4 | 3.2.0 |

Estas diferenças já existiam no ZIP e podem afetar o carregamento. Verificar o ambiente guardado com o artefacto no MLflow, sobretudo quando o treino foi local. Os testes HTTP detetam algumas incompatibilidades técnicas. Duas previsões válidas não comprovam a qualidade estatística nem garantem que todos os atributos estejam corretos.

O endpoint `/metrics` expõe o URI configurado. A verificação depende do formato `model_info{model_uri="models:/xgboost_v1/4"} 1.0`. Se houver alterações ao nome, às etiquetas ou ao formato da métrica, atualizar também o passo de confirmação. O URI reportado não é uma verificação criptográfica do artefacto.

## 6. Ficheiros e consequências do merge

| Ficheiro | Função |
|---|---|
| `.github/workflows/01_continuous_integration.yml` | O PR executa testes e build sem deploy. Um push para `dev` ou `main` publica a imagem e chama o 02. |
| `.github/workflows/02_continuous_deployment.yml` | Distingue deploy de código e atualização só de modelo. Serializa as alterações por ambiente. |
| `.github/workflows/03_staging.yml` | Verificação automática e opção manual de staging. |
| `src/flight_delay/staging.py` | Comparação, teste prévio de compatibilidade e gestão do alias. |
| `tests/unit/test_staging.py` | Testes da política, das variantes e das salvaguardas. |
| `deploy/prometheus/targets.yml` | O alvo de staging passa para `10.6.0.65:8001`. |
| `docs/decisions/monitorizacao.md` e `docs/decisions/promocao_modelos.md` | Arquitetura e instruções da equipa. |

A instalação da monitorização continua no workflow 04, na VM1. Quando o PR chegar a `main`, confirmar também a variável de produção. Um push para `main` continua a fazer deploy do código de produção.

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

## 9. Verificação e operação

Antes do primeiro merge em `dev`, confirmar que as variantes partilham a mesma janela, classes e voos de avaliação. Totais iguais não provam identidade dos voos. Se não forem equivalentes, estabelecer uma base comum antes do deploy. Só utilizadores de confiança devem poder registar modelos, pois os contentores de teste carregam os artefactos. A VM3 precisa de memória para a API atual e uma candidata em simultâneo. As candidatas são testadas uma de cada vez.

Os testes unitários cobrem as sete variantes, a referência em serviço, métricas inválidas, empates, regressões, paginação, os ficheiros de avaliação e a mudança do alias entre nomes. Executar `python -m pytest tests/unit/test_staging.py -q` no ambiente do projeto.

Para uma primeira verificação real, registar uma variante elegível em ambiente controlado. Conferir o resumo do job 03, o URI da VM3 e o alias no MLflow. Sem novos modelos, confirmar na execução seguinte que o ID do contentor se manteve. Verificar que o URI de produção e o alias `champion` permanecem iguais. Confirmar também os erros de compatibilidade, o consumo de memória e a recuperação após uma falha.
