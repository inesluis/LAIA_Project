# Staging automático com descoberta de modelos e produção manual

**Guia da equipa · LAIA Project**

Um treino local regista o modelo e as métricas na VM1. O GitHub Actions consulta periodicamente o MLflow e compara as versões elegíveis de todos os modelos registados. Na VM3 fica a versão com maior pontuação que funcionar na imagem da API. A produção na VM2 continua dependente da decisão da equipa.

## 1. O que muda para cada colega

| Área | Impacto |
|---|---|
| Treino | O treino pode registar novos nomes sem editar a lista de candidatos. Não são necessários tokens GitHub nos computadores que treinam. |
| Serving | A imagem da API testa cada candidata num contentor temporário. Se faltar uma coluna, o seletor tenta outra candidata. Os ficheiros da API e os endpoints mantêm-se. |
| CI/CD | O 01 continua a publicar o código depois dos testes. O 02 faz o deploy. O 03 passa a chamar o 02 automaticamente e só substitui o modelo se houver melhoria compatível. |
| Monitorização | A VM1 deve alcançar a VM3 na porta 8001. O workflow 04 instala a configuração de monitorização em `main`. |
| Produção | A aprovação, o alias `champion` e a escolha do URI de produção continuam a cargo da equipa. |

## 2. Onde corre cada componente

| Máquina | Labels do runner | Serviços e endereço |
|---|---|---|
| VM1 | `tracking` | MLflow em `10.6.0.80:5000`, Prometheus e Grafana dos dois ambientes |
| VM2 | `model-serving` | API de produção em `10.17.0.196:8080`, volume `api-prod-data` |
| VM3 | `staging`, `training` | API de staging em `10.6.0.65:8001`, volume `api-staging-data` e estrutura de treino |

O runner da VM3 chama-se `monitoring` (nome que vem de uma proposta inicial), mas os workflows escolhem-no pelas labels `staging` e `training`. O Prometheus e o Grafana correm na VM1. Os treinos podem continuar a correr nos computadores da equipa, desde que consigam registar as runs no MLflow da VM1.

### Quando acontece a atualização

- **Primeira instalação.** Definir `MLFLOW_TRACKING_URI=http://10.6.0.80:5000` no ambiente de staging e fazer deploy de `dev`. O seletor descobre as versões mesmo sem `MODEL_URI`. Se definido, esse URI numérico serve para desempatar na ausência de modelo em serviço ou de alias. Sem qualquer configuração de MLflow nem modelo anterior, um deploy de código ainda permite o modelo de demonstração.
- **Atualização automática.** O workflow 03 tem um agendamento para os minutos 07, 22, 37 e 52 de cada hora. O treino pode terminar em qualquer computador. Na próxima execução, o runner consulta o MLflow sem um novo push nem intervenção do colega. Pode haver atrasos no GitHub Actions. Não existe uma ligação direta entre o fim do treino e o início do job.
- **Ativação.** O ficheiro 03 e o 02 que ele chama têm de chegar à branch predefinida do GitHub. Se for `main`, ter apenas o merge em `dev` ainda não ativa o agendamento. É necessário que o ambiente `staging` permita a execução a partir da branch predefinida sem aprovação manual. Confirmar também que o runner da VM3 (label `staging`) está online e que a imagem instalada pelo CI já contém os comandos `rank`, `probe` e `confirm`.
- **Execução antecipada.** Em Actions → Atualizar modelo de staging → Run workflow, selecionar `dev`. O botão serve para testar ou antecipar uma verificação.
- **Separação do código e do modelo.** Uma atualização periódica usa o ID da imagem do contentor `api-staging` na VM3. Mesmo que o agendamento seja executado a partir de `main`, não instala a imagem de produção. Sem melhoria compatível, a API continua a correr sem reinício. Num push para `dev`, a imagem de código é nova, por isso a API é atualizada mesmo que continue a servir o mesmo modelo.

[Documentação do agendamento do GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

```mermaid
flowchart TD
    T["Treino de modelos"] --> M["Registo no MLflow da VM1"]
    R["03 · Agendamento"] --> D["02 · Verificação na VM3"]
    C["01 · Push para dev"] --> D
    M --> D
    D --> Q{"Há versões com as três métricas?"}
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

Cada variante de treino pode usar um nome próprio no registo. O MLflow mantém um contador de versões próprio em cada nome. Assim, `models:/xgboost_v7/1` pode superar `models:/xgboost_v1/8`. O número 1 numa família e o número 8 noutra não indicam qual é o melhor modelo.

### Como o código decide

1. **`registry()`** percorre todas as páginas de `search_model_versions` sem filtrar pelo nome. Inclui versões antigas e novas, por exemplo `xgboost_v8`, `xgboost_v100` e `random_forest`. Cada referência segue o formato `models:/nome/versão`, com versão inteira positiva. Nomes com separadores de URI, aspas duplas, barras invertidas ou caracteres de controlo são ignorados com aviso. Só entram modelos registados, não basta existir uma run de treino.
2. **`scores()`** lê apenas os metadados e as métricas do MLflow. A versão deve estar `READY`, com run ativa e `FINISHED`. Exige três valores entre 0 e 1. Ignora versões incompletas, mesmo quando se trata da V1 anterior. Uma indisponibilidade do servidor interrompe a seleção.
3. **`rank()`** ordena todas as versões válidas por pontuação decrescente, sem arredondamento adicional. Calcula `0,50 × f1_macro + 0,25 × precision_ontime + 0,25 × recall_severe_delay`. A precisão indica a fração de voos realmente pontuais entre os classificados como pontuais. Uma descida numa métrica pode ser compensada por outras.
4. Em empate prefere a versão da VM3, na ausência desta o alias `staging` ou, por último, a referência inicial. Desempata as restantes pelo URI. Se houver vários aliases de staging ou divergência entre o alias e a versão em serviço, conferir `/metrics` e corrigir o registo antes de repetir.
5. Os ficheiros de treino e de avaliação, o número de linhas, a matriz de confusão e a versão do scikit-learn não filtram a lista. A ordenação inclui alternativas empatadas e de menor pontuação. Numa verificação periódica com a mesma imagem, quando chega à versão já em execução, o workflow mantém o serviço sem o reiniciar. Num deploy de código testa também a versão anterior se chegar a ela.
6. **`probe()`** abre a API num processo isolado com o modelo candidato. Usa o carregamento real de `app.py`, os schemas e a função de `/classify` com dois voos. Não publica uma porta nem monta o volume de dados. Se falhar, o workflow tenta a próxima candidata sem parar a API ativa.
7. Depois da troca, o 02 verifica por HTTP `/health`, `/classify` e o URI reportado em `/metrics`. Só então **`confirm()`** atribui `staging` à nova versão. Quando muda de família, remove o alias `staging` anterior. Não altera `champion`. Se falhar durante a troca efetiva do serviço, tenta o rollback e termina a execução.

### Exemplo fictício

| Modelo | Precisão on_time | F1 macro | Recall grave | Pontuação |
|---|---:|---:|---:|---:|
| `xgboost_v1/1` | 0,90 | 0,65 | 0,55 | 0,6875 |
| `xgboost_v8/1` | 0,84 | 0,68 | 0,52 | 0,6800 |
| `xgboost_v7/1` | 0,72 | 0,75 | 0,60 | 0,7050 |

No deploy de uma imagem nova, se a V7 falhar ao carregar, a V1 fica em primeiro lugar entre as alternativas. Se passar os testes, recebe o alias. Se falhar no teste temporário, segue-se a V8. Sem versões elegíveis ou sem qualquer previsão válida, o workflow falha antes de substituir o serviço. Uma falha nos testes HTTP após a troca aciona o rollback.

**Âmbito do registo.** A seleção assume que este Registry é da equipa e que existe um único alias `staging` entre os modelos considerados. Se existirem vários, a operação para antes de alterar os aliases. Só a equipa de confiança deve poder registar modelos nesta instância. Validar as métricas não garante que um artefacto seja seguro para carregar.

**Ativação.** Atualizar o workflow 02 e a imagem da API através do deploy de `dev` na VM3. O workflow 03 reutiliza a imagem instalada. Para as execuções agendadas, a branch predefinida também precisa da nova versão do 02. Cada novo modelo registado será considerado na próxima execução, sem repetir o treino.

## 4. Impacto no treino e limites da comparação

O `train.py` e os scripts V1 a V7 já registam as três métricas, incluindo `precision_ontime` com esta grafia. A seleção não altera o treino nem exige novos artefactos.

Treinos diferentes podem ser comparados com a mesma avaliação. Se os próprios conjuntos de teste tiverem níveis de dificuldade ou distribuições diferentes, a pontuação pode favorecer um modelo avaliado em voos mais fáceis. Antes de aprovar produção, convém avaliar os finalistas no mesmo conjunto de voos e confirmar as definições das três classes.

**Decisão metodológica pendente.** Os scripts usam resultados de `X_test`. Escolher versões repetidamente com estes resultados deixa de reservar esse período para um teste final independente. Para uma medição final imparcial, acordar uma janela de validação para seleção e reservar um período separado para o teste final. Esta alteração não cria outro conjunto de dados nem repete a avaliação.

## 5. Impacto no serving e na API

A pasta `src/flight_delay/serving/`, os contratos dos pedidos, as respostas, o SQLite e os Dockerfiles mantêm-se. O módulo novo fica em `src/flight_delay/staging.py`. A imagem da API já inclui `src/` e MLflow. O seletor é executado pelo deploy e não acrescenta consultas ao MLflow em cada previsão.

Uma versão treinada com scikit-learn 1.5.2 pode falhar ao carregar com 1.9.1, por exemplo com um erro em `_RemainderColsList`. A ordenação continua a ler as métricas dessa versão. É o teste na imagem da API que descobre a incompatibilidade e permite tentar outra versão. Duas previsões válidas demonstram compatibilidade básica. A equipa deve verificar a qualidade dos atributos calculados pelo serving.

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

- [ ] **Infraestrutura** — confirmar o runner da VM3 (label `staging`), com Docker, Bash, Python 3, curl e acesso ao GHCR. Verificar que um contentor da VM3 consegue aceder ao MLflow e aos artefactos da VM1.
- [ ] **Treino e serving** — conferir as três métricas e a compatibilidade das dependências de pelo menos uma versão.
- [ ] **CI/CD** — em **Settings → Environments → staging**, configurar `MLFLOW_TRACKING_URI`. Confirmar a imagem instalada e o URI efetivo no endpoint `/metrics`.
- [ ] **Equipa** — rever o impacto dos pesos de 0,50 para F1 macro, 0,25 para precisão on_time e 0,25 para recall grave antes de aprovar produção.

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

Só utilizadores de confiança devem poder registar modelos, pois os contentores de teste carregam os artefactos. A VM3 precisa de memória para a API atual e uma candidata em simultâneo. As candidatas são testadas uma de cada vez.

Os testes unitários cobrem V1 a V7, nomes novos, a referência em serviço, métricas inválidas, empates, compensação entre métricas, paginação, datasets diferentes e a mudança do alias entre nomes. Executar `python -m pytest tests/unit/test_staging.py -q` no ambiente do projeto.

Para uma primeira verificação real, registar uma variante elegível em ambiente controlado. Conferir o resumo do job 03, o URI da VM3 e o alias no MLflow. Sem novos modelos, confirmar na execução seguinte que o ID do contentor se manteve. Verificar que o URI de produção e o alias `champion` permanecem iguais. Confirmar também os erros de compatibilidade, o consumo de memória e a recuperação após uma falha.
