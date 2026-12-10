# Configuração das VMs e dos Self-Hosted Runners

**Projeto:** LAIA_Project — End-to-End MLOps Pipeline for Flight Delay Severity Prediction
**Datas:** 1 e 4 de novembro de 2026 (VM1 e VM2) · 5 de dezembro de 2026 (VM3)
**Repositório:** `inesluis/LAIA_Project`

---

## 1. Contexto e objetivo

O enunciado exige pelo menos duas VMs. O projeto usa três:

- **VM1** — servidor MLflow (tracking de experiências e model registry), monitorização (Prometheus e Grafana, a vigiar a produção e o staging, decidido a 5 dez, secção 11.7) e, opcionalmente, DVC
- **VM2** — produção: container da API de inferência (`/classify`, `/labels`) registada no leaderboard, na porta 8080
- **VM3** — staging: container da API de staging, na porta 8001 (desde 8 dez)

As secções 2 a 9 descrevem a configuração da **VM2**. A secção 10 descreve a **VM1** (tracking / MLflow) e a secção 11 a **VM3**.

| VM | Hostname | IP | RAM | Runner | Labels próprias |
|---|---|---|---|---|---|
| VM1 — tracking e monitorização | `ubuntu24` | `10.6.0.80/16` | 2.9 GB | `tracking` | `tracking` |
| VM2 — produção | `ubuntu-desktop24` | `10.17.0.196/24` | 4 GB | `model-serving` | `model-serving` |
| VM3 — staging e treino | por confirmar (`hostname`) | `10.6.0.65` | 2.9 GB | `monitoring` | `staging`, `training` (até 10 dez: `monitoring`) |

### Porque é necessário um self-hosted runner

As VMs estão dentro da rede do DEI e **não são acessíveis a partir do exterior**. Os runners gratuitos do GitHub correm nos servidores do GitHub e não conseguem chegar à VM para fazer deploy. Além disso, têm recursos limitados para treino e deploy.

Um **self-hosted runner** é um programa instalado na própria VM que abre uma ligação **de saída** para o GitHub e fica à espera de jobs. Quando um workflow indica `runs-on` com as labels deste runner, o job é executado dentro da VM. Como a ligação parte da VM, não é preciso expô-la à internet.

```
push no GitHub ──► GitHub Actions ──► runner na VM2 (ligação de saída) ──► Docker ──► API
```

---

## 2. Caracterização da VM

| Campo | Valor |
|---|---|
| Hostname | `ubuntu-desktop24` |
| Sistema operativo | Ubuntu 24.04.1 LTS (codename `noble`) |
| Virtualização | Xen HVM domU (infraestrutura DEI) |
| CPU | Intel Xeon Gold 6326 × 4 |
| RAM | 4 GB |
| IP (rede interna DEI) | `10.17.0.196/24` |
| Utilizador | `admin` |

```bash
ip a
```
Lista as interfaces de rede e os respetivos endereços IP. A interface `enX0` tem o IP privado `10.17.0.196`, só acessível a partir da rede do DEI (ou via VPN).

### Acesso por SSH (recomendado)

A consola da VM não suporta copiar e colar a partir do Windows, e o layout de teclado da consola pode não coincidir com o teclado português. A forma mais fiável de trabalhar é por SSH.

Na VM:
```bash
sudo apt install openssh-server      # instala o servidor SSH
sudo systemctl enable --now ssh      # ativa o serviço e arranca-o já
```

No Windows (PowerShell):
```powershell
Test-NetConnection 10.17.0.196 -Port 22   # testa se a porta 22 da VM está acessível
ssh admin@10.17.0.196                      # abre uma sessão remota na VM
```

---

## 3. Instalação do GitHub Actions Runner

### 3.1 Dependências

```bash
sudo apt install curl
```
Instala o `curl`, usado para descarregar ficheiros a partir da linha de comandos.

### 3.2 Download e verificação

```bash
mkdir actions-runner && cd actions-runner
```
Cria a pasta onde o runner vai ficar e entra nela.

```bash
curl -o actions-runner-linux-x64-2.338.0.tar.gz -L https://github.com/actions/runner/releases/download/v2.338.0/actions-runner-linux-x64-2.338.0.tar.gz
```
Descarrega o runner (versão 2.338.0, Linux x64).
- `-o` define o nome do ficheiro de saída
- `-L` segue redirecionamentos (o GitHub redireciona os downloads para outro servidor)

```bash
echo "af4b794c1bc41d73d40535e3fe092a39f9679cd8d965954c2aca25a05ca41d32  actions-runner-linux-x64-2.338.0.tar.gz" | shasum -a 256 -c
```
Calcula o hash SHA-256 do ficheiro descarregado e compara-o com o valor publicado pelo GitHub. Garante que o ficheiro está **íntegro e não foi adulterado**.

> **Problema encontrado:** a primeira verificação devolveu `FAILED`. Havia uma gralha no URL (`actins-runner` em vez de `actions-runner`), e o `curl` descarregou uma página de erro "Not Found" de 9 bytes. A correção foi apagar o ficheiro e descarregá-lo de novo com o URL certo:
> ```bash
> rm actions-runner-linux-x64-2.338.0.tar.gz              # apaga o ficheiro inválido
> curl -o ... -L <URL correto>                              # volta a descarregar
> ls -lh actions-runner-linux-x64-2.338.0.tar.gz            # confirma o tamanho (dezenas de MB)
> ```
> Este caso mostra a utilidade da verificação por checksum.

```bash
tar xzf ./actions-runner-linux-x64-2.338.0.tar.gz
```
Extrai o arquivo comprimido:
- `x` extrai
- `z` descomprime gzip
- `f` indica o ficheiro

### 3.3 Registo do runner no repositório

```bash
./config.sh --url https://github.com/inesluis/LAIA_Project --token <TOKEN>
```
Regista o runner no repositório. O token obtém-se em **Settings → Actions → Runners → New self-hosted runner**. É temporário (expira ao fim de cerca de 1 hora) e não deve ser incluído no repositório nem na documentação.

Respostas dadas durante a configuração:

| Pergunta | Resposta | Observação |
|---|---|---|
| Runner group | *(Enter)* → `Default` | Os runner groups só existem em contas de organização. Num repositório pessoal só há o `Default`. A primeira tentativa com `model-serving` falhou por esse motivo. |
| Runner name | `model-serving` | Nome identificativo do runner |
| Additional labels | *(Enter)* | Ficaram só as labels automáticas `self-hosted`, `Linux`, `X64` |
| Work folder | *(Enter)* → `_work` | Pasta onde os jobs fazem checkout do código |

```bash
./run.sh
```
Arranca o runner em primeiro plano, para testar. O output `Listening for Jobs` confirma que está ligado ao GitHub. Para parar: `Ctrl+C`.

### 3.4 Instalação como serviço

Com o `run.sh`, o runner para quando o terminal fecha. Para funcionar de forma permanente, instala-se como serviço do `systemd`:

```bash
sudo ./svc.sh install
```
Cria o serviço `actions.runner.inesluis-LAIA_Project.model-serving.service`, configurado para correr como o utilizador `admin`, e ativa-o no arranque do sistema.

```bash
sudo ./svc.sh start
```
Inicia o serviço.

```bash
sudo ./svc.sh status
```
Mostra o estado do serviço. O esperado é `active (running)`, `enabled` e, nos logs, `Connected to GitHub` e `Listening for Jobs`.

O runner passa a:
- correr em segundo plano, sem depender de um terminal aberto
- arrancar automaticamente quando a VM reinicia

---

## 4. Instalação do Docker

A API de inferência vai correr num container. Por isso, a VM precisa do Docker.

### 4.1 Repositório oficial do Docker

```bash
sudo apt update
```
Atualiza a lista de pacotes disponíveis.

```bash
sudo apt install -y ca-certificates curl
```
Garante que estão instalados os certificados TLS e o `curl`, necessários para aceder ao repositório do Docker por HTTPS. O `-y` responde "sim" automaticamente.

```bash
sudo install -m 0755 -d /etc/apt/keyrings
```
Cria a pasta `/etc/apt/keyrings` com permissões `0755`. É onde ficam as chaves GPG de repositórios externos.

```bash
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
```
Descarrega a chave GPG oficial do Docker, usada para verificar que os pacotes vêm mesmo do Docker.
- `-f` falha em erros HTTP
- `-s` modo silencioso
- `-S` mostra erros mesmo em modo silencioso
- `-L` segue redirecionamentos

```bash
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
```
Adiciona o repositório do Docker às fontes do `apt`:
- `$(dpkg --print-architecture)` → arquitetura do sistema (`amd64`)
- `$(. /etc/os-release && echo $VERSION_CODENAME)` → versão do Ubuntu (`noble`)
- `signed-by=` → só aceita pacotes assinados com a chave descarregada antes
- `sudo tee` → escreve o resultado num ficheiro de sistema (precisa de privilégios de administrador)

### 4.2 Instalação

```bash
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```
Instala:

| Pacote | Função |
|---|---|
| `docker-ce` | Docker Engine (o daemon que gere os containers) |
| `docker-ce-cli` | Comando `docker` |
| `containerd.io` | Runtime de containers usado pelo Docker |
| `docker-buildx-plugin` | Build de imagens (`docker build`) com BuildKit |
| `docker-compose-plugin` | `docker compose`, para gerir vários containers com um ficheiro YAML |

Versão instalada: **Docker 29.9.2**. O `git` foi instalado também como dependência, e é necessário ao runner para fazer checkout do código.

### 4.3 Permissões

```bash
sudo usermod -aG docker admin
```
Adiciona o utilizador `admin` ao grupo `docker`, o que permite usar o Docker sem `sudo`. É necessário porque o runner corre como `admin` e os workflows vão executar comandos `docker`.
- `-a` acrescenta, sem remover os grupos existentes
- `-G` indica o grupo

```bash
cd ~/actions-runner
sudo ./svc.sh stop
sudo ./svc.sh start
```
Reinicia o serviço do runner. As permissões de grupo só se aplicam a processos novos, por isso o runner tem de reiniciar para "ver" o grupo `docker`.

### 4.4 Teste

```bash
newgrp docker
```
Aplica o grupo `docker` à sessão de terminal atual, sem ser preciso fazer logout e login.

```bash
docker run hello-world
```
Descarrega a imagem de teste `hello-world` do Docker Hub e corre-a num container. O output `Hello from Docker!` confirma que:
- o Docker está instalado e funcional
- o utilizador `admin` tem permissões
- a VM tem acesso à internet para descarregar imagens

### Porque não se instalam bibliotecas Python (FastAPI, scikit-learn, etc.) na VM

As dependências da aplicação ficam **dentro da imagem Docker**, definidas no `requirements.txt` e instaladas no `Dockerfile`:

```
requirements.txt ──► Dockerfile (pip install) ──► imagem ──► container na VM
```

A VM só precisa do **Docker**, do **runner** e do **git**. O ambiente de execução fica definido e versionado no repositório, o que o torna **reprodutível** e independente da máquina. Para mudar de VM, basta instalar o Docker e o runner.

---

## 5. Teste ponta a ponta do runner

Foi criado o workflow `.github/workflows/test-runner.yml` num branch `ci/test-runner`:

```yaml
name: Test self-hosted runner
on:
  workflow_dispatch:
  push:
    branches: [ci/test-runner]
jobs:
  test:
    runs-on: [self-hosted, Linux, X64]
    steps:
      - uses: actions/checkout@v4
      - run: hostname && whoami && docker --version
```

- `workflow_dispatch` permite correr o workflow manualmente no separador **Actions**. O botão "Run workflow" só aparece quando o ficheiro está no branch principal.
- `push` em `ci/test-runner` dispara o workflow automaticamente em cada push para esse branch. Foi este o trigger usado, para testar sem mexer em `main`.
- `runs-on` indica as labels que o runner tem de ter.
- `actions/checkout` faz checkout do código do repositório na VM.
- O passo `run` mostra o hostname, o utilizador e a versão do Docker.

Comandos usados no PC local:
```bash
git checkout -b ci/test-runner                                   # cria o branch de teste e muda para ele
git add .github/workflows/test-runner.yml                        # adiciona o workflow ao staging do git
git commit -m "ci: add workflow to test self-hosted runner"      # cria o commit
git push -u origin ci/test-runner                                # envia o branch para o GitHub e define o upstream
```

### Resultado

Excertos do log da execução:
```
Runner name: 'model-serving'
Machine name: 'ubuntu-desktop24'
Working directory is '/home/admin/actions-runner/_work/LAIA_Project/LAIA_Project'
ubuntu-desktop24
admin
Docker version 29.9.2, build a82e528
```

Isto confirma que:
1. o job foi executado na VM2 e não num servidor do GitHub
2. o código do repositório foi copiado para a pasta `_work` do runner
3. o job corre como `admin` e consegue usar o Docker sem `sudo`

A cadeia **push no GitHub → job na VM2 → Docker** está funcional.

> **Aviso no log:** `Node.js 20 is deprecated ... actions/checkout@v4`. Não afeta o funcionamento, mas nos próximos workflows deve usar-se `actions/checkout@v5`.

---

## 6. Labels e seleção de runners

O campo `runs-on` seleciona runners pelas **labels**, não pelo **nome**. O job vai para um runner que tenha **todas** as labels indicadas.

Neste momento o runner tem:
- **Nome:** `model-serving`
- **Labels:** `self-hosted`, `Linux`, `X64`

Para usar `runs-on: [self-hosted, model-serving]` ou apenas `runs-on: model-serving`, é preciso adicionar a label em **Settings → Actions → Runners → model-serving → Labels**. Até lá, um job com essa label fica parado em "Waiting for a runner".

Isto torna-se importante quando existir um runner na VM1. Esse runner também terá `self-hosted, Linux, X64`, por isso, sem labels próprias, um job de deploy pode acabar na máquina errada. Esquema proposto:

| VM | Label | Jobs |
|---|---|---|
| VM1 | `tracking` (já configurada) | promoção de modelos no MLflow; deploy da monitorização (`04_monitoring.yml`) |
| VM2 | `model-serving` | deploy da API de **produção** |
| VM3 | `staging`, `training` (desde 10 dez; antes `monitoring`, ver 11.9) | deploy da API de **staging**; **treino**. O runner continua a chamar-se `monitoring`, nome que vem da proposta de 5 dez (11.1); a monitorização ficou na VM1 |

Os três runners estão `Idle` em **Settings → Actions → Runners** (5 dez).

---

## 7. Decisões sobre ambientes (Staging / Production)

O enunciado pede *promotion between stages (e.g., "Staging", "Production")*.

> **Atualização (dezembro):** esta secção descreve a opção do checkpoint. Desde então:
> - a produção passou para a porta **8080**, a registada no leaderboard (PR #15; a 8000 está bloqueada);
> - a 1 dez, a equipa decidiu passar o staging para uma **terceira VM**. A VM3 foi configurada a 5 dez (secção 11). A VM2 fica só com a produção.

### Opção adotada para o checkpoint: os dois ambientes na VM2

| Branch | Ambiente | Modelo (MLflow Registry) | Container | Porta |
|---|---|---|---|---|
| `dev` | Staging | versão em *Staging* | `api-staging` | 8001 |
| `main` | Production | versão em *Production* | `api-prod` | 8000 |

Cuidados:
- nomes de container e portas diferentes, para um deploy não substituir o outro
- um runner executa um job de cada vez (os outros ficam em fila)
- 4 GB de RAM obrigam a modelos leves, o que está alinhado com o requisito de eficiência computacional do enunciado
- usar `concurrency` para evitar deploys sobrepostos do mesmo ambiente:
  ```yaml
  concurrency:
    group: deploy-${{ github.ref_name }}
    cancel-in-progress: true
  ```

O endpoint registado para a avaliação centralizada é o de **produção**.

### Alternativa futura: separar em três VMs ✅ adotada em dezembro

O enunciado permite mais do que duas VMs ("at least two"). Separar staging e produção daria isolamento total, mas implica pedir outra VM ao Helpdesk do DEI e manter mais uma máquina. Só se justifica com um motivo concreto (falta de recursos na VM2 ou necessidade de isolar a produção). A mudança seria apenas trocar a label no `runs-on` do workflow de staging.

Os dois motivos apareceram: a VM2 passou a guardar as previsões e as labels numa base de dados que cresce, e a produção responde ao leaderboard. Ver a secção 11.

---

## 8. Justificação (para o relatório e para a defesa)

- **Self-hosted runner:** as VMs estão dentro da rede do DEI e não são acessíveis do exterior, por isso só um runner na própria VM consegue fazer deploy. Os runners gratuitos do GitHub também têm recursos limitados. É a abordagem recomendada no enunciado.
- **Serviço systemd:** garante disponibilidade contínua do runner e arranque automático após reinícios.
- **Docker:** isola as dependências da aplicação, torna o ambiente reprodutível e independente da VM, e é um requisito explícito do enunciado.
- **Verificação de checksum:** garante a integridade do software instalado (e detetou um download inválido).
- **Labels distintas por VM:** cada job corre na máquina certa.

---

## 9. Próximos passos

- [x] Adicionar a label `model-serving` ao runner
- [x] Atualizar workflows para `actions/checkout@v5`
- [ ] Fazer merge do branch `ci/test-runner` via pull request, ou apagá-lo
- [ ] Criar o `Dockerfile` e a API FastAPI com o endpoint `/classify`
- [ ] Criar os workflows de deploy (`dev` → staging, `main` → produção)
- [ ] Configurar o runner da VM1 com label `tracking`
- [ ] Resolver a ligação VM2 → VM1:5000 (ver 10.3)
- [ ] Instalar o Docker na VM1
- [ ] Arrancar o servidor MLflow com Docker Compose (ver 10.5)
- [ ] Criar a variável `MLFLOW_TRACKING_URI` no GitHub
- [ ] Workflow de treino (`runs-on: [self-hosted, training]`, na VM3: decidido a 5 dez, ver 11.1 e 11.9)
- [ ] Registar o endpoint para a avaliação centralizada (checkpoint de 10 de novembro)

---

## 10. VM1 — Tracking (MLflow)

### 10.1 Runner

O processo foi o mesmo da VM2 (secção 3), com estas diferenças:

| Pergunta | Resposta |
|---|---|
| Runner group | *(Enter)* → `Default` |
| Runner name | `tracking` |
| Additional labels | `tracking` |
| Work folder | *(Enter)* → `_work` |

Desta vez a label foi adicionada logo no registo. Os jobs para esta máquina usam:
```yaml
runs-on: [self-hosted, tracking]
```

O runner foi instalado como serviço (`sudo ./svc.sh install` e `sudo ./svc.sh start`). O serviço chama-se `actions.runner.inesluis-LAIA_Project.tracking.service` e está `active (running)`, com o estado `Listening for Jobs`.

### 10.2 Recursos

```bash
ip a        # endereço IP da VM
free -h     # memória RAM e swap disponíveis
df -h /     # espaço em disco na partição raiz
```

| Recurso | Valor |
|---|---|
| IP | `10.6.0.80/16` (atribuído por DHCP) |
| RAM | 2.9 GB (≈2.5 GB disponíveis) + 1.5 GB swap |
| Disco | 23 GB (17 GB livres) |

Implicações:
- Chega para o servidor MLflow e para treinos leves. Carregar os dados completos de 2022–2023 em memória de uma só vez pode esgotar a RAM, por isso convém usar amostras, leitura por partes ou modelos eficientes (por exemplo LightGBM).
- Não compensa usar PostgreSQL como backend do MLflow: gasta RAM e o SQLite chega para uma equipa de quatro pessoas.

### 10.3 Rede entre as VMs

As VMs estão em **sub-redes diferentes** (`10.6.0.0/16` e `10.17.0.0/24`). Testes feitos a partir da VM2:

```bash
ping -c 3 10.6.0.80
```
Envia três pacotes ICMP para a VM1. **Resultado:** 0% de perda, cerca de 0.5 ms. O `ttl=63` mostra que há um router entre as sub-redes. As VMs comunicam.

```bash
curl http://10.6.0.80:5000
```
**Resultado:** ficou pendurado. Sem nada a escutar na porta e sem firewall, o normal seria um `Connection refused` imediato. Ficar pendurado indica que **há uma firewall a descartar os pacotes**, na VM1 ou na rede do DEI.

Diagnóstico pendente:

1. Ver a firewall da VM1:
   ```bash
   sudo ufw status                                                   # mostra se a firewall está ativa
   sudo ufw allow from 10.17.0.196 to any port 5000 proto tcp        # se ativa: abre a porta 5000 só para a VM2
   ```
2. Pôr um servidor temporário na porta 5000 da VM1:
   ```bash
   python3 -m http.server 5000 --bind 0.0.0.0      # serve a pasta atual por HTTP em todas as interfaces
   ```
   E testar a partir da VM2:
   ```bash
   curl -m 5 http://10.6.0.80:5000                 # -m 5: desiste ao fim de 5 segundos
   ```
   - Se aparecer uma listagem HTML, a porta está acessível.
   - Se der timeout com o ufw inativo, o bloqueio está na rede do DEI. É preciso pedir ao Helpdesk que permita TCP da VM2 para a porta 5000 da VM1.

**IP dinâmico:** o `dynamic` e o `valid_lft` no output do `ip a` indicam que o IP é atribuído por DHCP e pode mudar. Mitigações:
- pedir ao Helpdesk do DEI um IP fixo ou uma reserva DHCP
- ver se existe um nome DNS interno (`nslookup 10.6.0.80`) e usá-lo em vez do IP
- guardar o endereço **num só sítio**: a variável `MLFLOW_TRACKING_URI` no GitHub (ver 10.6)

### 10.4 Arquitetura do MLflow

O servidor MLflow é o ponto central de registo de experiências e modelos. Tem três componentes:

| Componente | O que guarda | Onde |
|---|---|---|
| **Tracking server** | API e interface web (porta 5000) | processo `mlflow server` |
| **Backend store** | runs, parâmetros, métricas, registry (versões e aliases) | base de dados SQLite |
| **Artifact store** | modelos serializados, gráficos, ficheiros de dependências | pasta em disco na VM1 |

```
PC da equipa (via VPN) ──┐
                         ├──► MLflow (VM1:5000) ◄── job de deploy na VM2
job de treino (VM3) ─────┘        │                (descarrega o modelo "production")
                          registry: flight-delay v1, v2, v3...
```

Ciclo de vida de um modelo:
1. **Treino** (no PC ou num workflow na VM3): regista parâmetros, métricas e o modelo, e cria uma nova versão no registry.
2. **Promoção**: a versão escolhida recebe o alias `@staging` e, depois de validada, `@production`. Nas versões recentes do MLflow, os "stages" clássicos (Staging/Production) estão descontinuados e foram substituídos por **aliases**, que cumprem o mesmo papel de promoção pedido no enunciado.
3. **Deploy** (na VM2): o workflow vai buscar `models:/flight-delay@production` e arranca a API com esse modelo.

Com a opção `--serve-artifacts`, os clientes enviam e recebem os artefactos **através do servidor**, na porta 5000. Não é preciso partilhar pastas nem abrir outras portas.

### 10.5 Instalação do servidor MLflow

**1. Docker na VM1:** os mesmos comandos da secção 4, incluindo `sudo usermod -aG docker admin` e o reinício do serviço do runner.

**2. Docker Compose** em `~/mlflow/docker-compose.yml` (deve ficar também versionado no repositório, por exemplo em `infra/mlflow/`):

```yaml
services:
  mlflow:
    image: ghcr.io/mlflow/mlflow:<versão>   # fixar uma versão concreta, para reprodutibilidade
    container_name: mlflow
    restart: unless-stopped                 # volta a arrancar quando a VM reinicia
    ports:
      - "5000:5000"                         # porta da VM : porta do container
    volumes:
      - ./data:/mlflow                      # base de dados e artefactos persistem fora do container
    command: >
      mlflow server
      --backend-store-uri sqlite:////mlflow/mlflow.db
      --artifacts-destination /mlflow/artifacts
      --serve-artifacts
      --host 0.0.0.0
      --port 5000
```

Opções do `mlflow server`:

| Opção | Função |
|---|---|
| `--backend-store-uri sqlite:////mlflow/mlflow.db` | base de dados SQLite para runs, métricas e registry (4 barras = caminho absoluto) |
| `--artifacts-destination /mlflow/artifacts` | pasta onde ficam os artefactos |
| `--serve-artifacts` | o servidor funciona como proxy dos artefactos (os clientes não precisam de acesso direto ao disco) |
| `--host 0.0.0.0` | aceita ligações de outras máquinas, e não só de `localhost` |
| `--port 5000` | porta do servidor |

```bash
cd ~/mlflow
docker compose up -d       # cria e arranca o container em segundo plano
docker compose logs -f     # segue os logs (Ctrl+C para sair, o container continua a correr)
docker compose ps          # mostra o estado do container
```

**3. Testar:**
- a partir da VM2: `curl -m 5 http://10.6.0.80:5000`
- a partir do PC (com VPN): abrir `http://10.6.0.80:5000` no browser

Se aparecer um erro de *host* inválido ou 403, é a proteção de *Host header* das versões recentes do MLflow. Resolve-se com a opção `--allowed-hosts` (ver a documentação da versão usada).

### 10.6 Integração com o resto do pipeline

**Variável no GitHub:** em **Settings → Secrets and variables → Actions → Variables**, criar:
```
MLFLOW_TRACKING_URI = http://10.6.0.80:5000
```
O código e os workflows leem sempre esta variável, nunca o IP escrito diretamente. Se o IP mudar, só se altera este valor.

**Código de treino (exemplo):**
```python
import mlflow

mlflow.set_experiment("flight-delay-severity")          # agrupa os runs numa experiência
with mlflow.start_run():                                # abre um run
    mlflow.log_params(params)                           # regista hiperparâmetros
    mlflow.log_metrics({"macro_f1": f1})                # regista métricas
    mlflow.sklearn.log_model(model, name="model",
                             registered_model_name="flight-delay")   # guarda o modelo e cria uma versão no registry
```
O cliente MLflow lê `MLFLOW_TRACKING_URI` automaticamente a partir das variáveis de ambiente.

**Workflows previstos:**

| Workflow | Runner | Função |
|---|---|---|
| `train.yml` | `[self-hosted, training]` (VM3) | treina, regista no MLflow da VM1, cria uma versão nova |
| promoção | `[self-hosted, tracking]` | atribui `@staging` / `@production` (manual via `workflow_dispatch` ou automática se as métricas melhorarem) |
| `02_continuous_deployment.yml` (chamado pelo `01`) | produção: `[self-hosted, model-serving]` (VM2) · staging: `[self-hosted, staging]` (VM3, ver 11.6 e 11.9) | arranca a API com o `MODEL_URI` do ambiente, faz o smoke test e o rollback se falhar |

### 10.7 Cuidados

- **Sem autenticação por defeito:** qualquer pessoa na rede do DEI consegue aceder ao MLflow. Na rede interna é aceitável, mas deve ser referido no relatório. O MLflow suporta *basic auth* opcional.
- **Backups:** copiar `~/mlflow/data` periodicamente. Se a VM se perder, perde-se o histórico de experiências, que é avaliado (20% da nota em "Experiment & Model Versioning").
- **Memória:** com 2.9 GB de RAM, o servidor MLflow e a monitorização (Prometheus + Grafana) competem por memória. Convém acompanhar com `free -h`. O treino corre na VM3.

---

## 11. VM3 — Staging

**Data:** 5 de dezembro de 2026 (atualizado a 8 dez)

### 11.1 Distribuição pelas três VMs

| VM | Decidido a 1 dez | Proposta de 5 dez (não adotada) | **Decidido a 5 dez** |
|---|---|---|---|
| VM1 | MLflow + monitorização do staging | Só MLflow | MLflow + **toda a monitorização** (um Prometheus e um Grafana) |
| VM2 | API de produção + monitorização da produção | Só a API de produção | Só a API de produção (mais o exportador de drift na 9101, previsto) |
| VM3 | API de staging + treino | API de staging + toda a monitorização | API de staging + **treino** |

> **Decisão final (5 dez):** a monitorização ficou toda na **VM1**, e não na VM3 como se propunha abaixo. As razões da proposta continuam a valer para a VM1, exceto «Há uma VM para isso» e «Proteger o MLflow». Esta última passa a ser um risco: o MLflow e a monitorização partilham 2,9 GB, e é preciso medir (11.8). O texto abaixo fica como registo da proposta.

A passagem do staging para a VM3 já estava decidida. A proposta muda só o sítio da monitorização. Razões:

| Razão | Explicação |
|---|---|
| Proteger o leaderboard | A VM2 tem 4 GB de RAM e uma base de dados a crescer. Um Prometheus e um Grafana lá competiam com a API de produção |
| Os alertas continuam a funcionar | Se a monitorização estivesse na VM2 e a VM2 caísse, ninguém era avisado |
| Menos trabalho | Monta-se e configura-se uma vez, em vez de duas |
| Tudo num painel | Staging e produção lado a lado, separados por uma etiqueta (`env`) |
| Há uma VM para isso | No portal do DEI, a VM3 chama-se «MONITORING» |
| Proteger o MLflow | A API precisa da VM1 para carregar o modelo quando arranca |

Contra a proposta:
- Na VM2, a monitorização teria acesso direto aos dados guardados (`monitoring.db`). Na VM3, a API tem de expor o que for preciso (o `/metrics`), ou tem de haver um pequeno serviço na VM2 que resuma os dados.
- A VM3 fica com o staging e a monitorização em 2,9 GB. Deve caber, mas só se sabe medindo (11.8).
- ⚠️ **O treino**, previsto para a VM3 a 1 dez, não cabe ao mesmo tempo que o staging e a monitorização em 2,9 GB. Se a proposta for aceite, o treino fica na VM1, onde já estão o MLflow e os `docker-compose.train*.yaml`.
- *(8 dez)* Com a monitorização na VM1, este argumento deixa de valer: **o treino ficou na VM3**, ao lado do staging. Um runner faz um job de cada vez, por isso um treino e um deploy de staging esperam um pelo outro.

### 11.2 Caracterização e acesso

| Campo | Valor |
|---|---|
| Sistema operativo | Ubuntu 24.04.1 LTS |
| IP | `10.6.0.65` (mesma rede da VM1, `10.6.0.0/16`) |
| RAM | 2.9 GB |
| Disco | 22.8 GB (20.6% ocupado, cerca de 18 GB livres) |
| Utilizador | `admin` |

```bash
ssh admin@10.6.0.65
```

Observações do primeiro acesso:
- O SSH avisou que a chave da VM3 é a mesma da VM1 (`This host key is known by the following other names/addresses: 10.6.0.80`). As duas VMs foram criadas a partir da mesma imagem. Não impede nada, mas fica registado.
- A VM pedia um reinício (`System restart required`) por causa de atualizações pendentes. Não se fez o `do-release-upgrade` para o Ubuntu 26.04, para não mudar o sistema a poucos dias da entrega.

### 11.3 Docker

Os mesmos passos da secção 4, com o `chmod` recomendado pela documentação do Docker:

```bash
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc        # todos os utilizadores podem ler a chave
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker $USER
newgrp docker
docker run hello-world
```

> **Problema encontrado:** o primeiro `sudo usermod -aG docker $USER` deu `group 'docker' does not exist`. O grupo `docker` só é criado quando o Docker é instalado. A ordem certa é instalar o Docker primeiro e só depois juntar o utilizador ao grupo.

### 11.4 Runner

O processo foi o da secção 3, com os comandos da página **Settings → Actions → Runners → New self-hosted runner → Linux** (já trazem a versão mais recente do runner e o token):

| Pergunta | Resposta |
|---|---|
| Runner group | *(Enter)* → `Default` |
| Runner name | `monitoring` |
| Additional labels | `monitoring` |
| Work folder | *(Enter)* → `_work` |

```bash
sudo ./svc.sh install && sudo ./svc.sh start && sudo ./svc.sh status
```

- O runner foi instalado **depois** do Docker e do `usermod`, por isso o serviço já arrancou com acesso ao Docker. Se a ordem fosse a contrária, era preciso reiniciá-lo (`sudo ./svc.sh stop && sudo ./svc.sh start`).
- **A VM3 não tem a label `model-serving`.** Se a tivesse, os deploys de produção podiam ir parar à VM3.
- Resultado: `monitoring` aparece `Idle` no GitHub, com as labels `self-hosted`, `Linux`, `X64`, `monitoring`.
- A 10 dez as labels próprias passaram a `staging` e `training` (11.9). O nome do runner não mudou.

### 11.5 Testes de rede (a partir da VM3)

| Teste | Comando | Resultado (5 dez) |
|---|---|---|
| MLflow na VM1 (o staging carrega o modelo daqui) | `curl -m 5 http://10.6.0.80:5000` | ✅ devolve a página do MLflow, sem mexer na firewall |
| Imagem da API no GHCR | `docker pull ghcr.io/inesluis/laia_project/api:staging` | ✅ descarregada sem login |
| API de produção na VM2 (o Prometheus vai precisar) | `curl -m 5 http://10.17.0.196:8080/health` | ✅ `{"status":"ok","model_loaded":true}` |

**A partir da VM1 (8 dez).** O Prometheus da VM1 tem de ler o `/metrics` do staging na VM3. Na altura do teste, o `api-staging` já corria na VM3 (`healthy`, imagem `:89e51a2…`, portas `0.0.0.0:8001->8000/tcp`).

| Teste | Comando | Resultado (8 dez) |
|---|---|---|
| Saúde do staging na VM3 | `curl -m 5 http://10.6.0.65:8001/health` | ✅ `{"status":"ok","model_loaded":true}` |
| Métricas do staging (o que o Prometheus lê) | `curl -m 5 http://10.6.0.65:8001/metrics \| head` | ✅ métricas em formato Prometheus (7007 bytes), sem mexer na firewall |

- O `curl: Failed writing body` que aparece no segundo teste não é um erro de rede. O `head` fecha a ligação depois de 10 linhas, enquanto o `curl` ainda está a escrever.
- Um teste com um container temporário na porta 8001 (`python -m http.server`) deu `port is already allocated`, porque o `api-staging` já usava essa porta. Não era preciso. O container foi apagado com `docker rm -f teste8001`.
- Falta confirmar a partir do próprio container do Prometheus, quando o alvo estiver configurado: `docker exec <prometheus> wget -qO- -T 5 http://10.6.0.65:8001/metrics`, ou o alvo `env="staging"` aparecer **UP** em `/targets`.

### 11.6 Passar o staging para a VM3

**Alteração no `02_continuous_deployment.yml`** (PR para o `dev`; staging na VM3 desde 8 dez; a label `monitoring` foi trocada por `staging` a 10 dez, ver 11.9):

```yaml
    # production -> VM2 (label model-serving) · staging -> VM3 (label staging; até 10 dez, monitoring)
    runs-on:
      - self-hosted
      - ${{ inputs.environment == 'staging' && 'staging' || 'model-serving' }}
```

A produção não é afetada: continua no runner `model-serving` e só é instalada a partir da `main`.

**Depois do merge no `dev`:**
1. No Actions, o log do job "Deploy (staging)" mostra `Runner name: 'monitoring'`.
2. Na VM3: `docker ps` (o `api-staging` na porta 8001), `curl localhost:8001/health` e `curl localhost:8001/metrics`.
3. Na VM2, só depois de o staging funcionar na VM3: `docker rm -f api-staging`. **O volume `api-staging-data` fica na VM2**, porque na VM2 não se usa `docker volume rm` (ver o `resumo-2026-12-01.md`). O staging na VM3 começa com um volume novo, vazio.

**Resultado (8 dez):** na VM3, `docker ps` mostra o `api-staging` `healthy` na porta 8001, e `curl localhost:8001/health` devolve `{"status":"ok","model_loaded":true}`. A VM1 também chega ao staging (11.5). Falta o passo 3, apagar o container antigo na VM2.

### 11.7 Monitorização (na VM1, decidido a 5 dez)

Um Prometheus e um Grafana na **VM1**, ao lado do MLflow. O deploy é feito pelo `.github/workflows/04_monitoring.yml` (PR #19, Carolina, branch `feature/monitoring`). Corre no runner `tracking`, só a partir do `main`, e precisa do secret do repositório `GRAFANA_PASSWORD`. Esta secção fica aqui porque a proposta original era pôr a monitorização na VM3.

- **Alvos do Prometheus:** a produção em `10.17.0.196:8080/metrics` (etiqueta `env: production`) e o staging em `10.6.0.65:8001/metrics` (etiqueta `env: staging`).
- **Exportador de drift e qualidade (previsto):** na VM2, porta 9101, lido pelo Prometheus da VM1. Assim, a monitorização não precisa de acesso direto à base de dados da VM2.
- **Testes de rede a partir da VM1:**

  | Destino | Resultado |
  |---|---|
  | VM2:9101 (exportador) | ✅ 7 dez, com um container temporário. Não há firewall pelo meio e as portas publicadas pelo Docker funcionam |
  | VM3:8001 (staging, `/health` e `/metrics`) | ✅ 8 dez (11.5) |
  | VM2:8080 (produção) | ✅ 8 dez |

- **Acesso:** o Grafana e o Datasette só se abrem por túnel SSH (`ssh -L 3000:localhost:3000 …`).
- **Recursos:** limites de memória por container (`mem_limit`) e retenção curta dos dados do Prometheus (`--storage.tsdb.retention.time=15d`), para não tirar memória ao MLflow.
- **Alerta principal:** `up{env="production"} == 0` durante 2 minutos. Avisa se a VM2 ou a API de produção caírem. É a principal razão para a monitorização não estar na VM2.
- **Password do Grafana:** passada por variável de ambiente, nunca escrita no repositório.
- O `/metrics` (PR #18) está no `dev`. A produção só o vai ter depois do próximo merge `dev → main`.

### 11.8 Por fazer

- [x] Docker instalado e testado (`hello-world`)
- [x] Runner `monitoring` instalado como serviço, `Idle` no GitHub
- [x] Testes de rede: MLflow, GHCR, API de produção
- [ ] Reiniciar a VM3 (atualizações pendentes)
- [x] PR com o `runs-on` novo (11.6) e confirmar o staging na VM3 (8 dez)
- [x] A VM1 chega ao staging (`10.6.0.65:8001`, `/health` e `/metrics`) (8 dez)
- [ ] Apagar o container `api-staging` da VM2
- [x] Decidir o sítio da monitorização: VM1 (5 dez, 11.1)
- [x] Labels `staging` e `training` adicionadas ao runner (10 dez, 11.9)
- [ ] Merge da mudança de label no `main`, confirmar um deploy de staging e só depois tirar a label `monitoring` (11.9)
- [x] Sítio do treino: VM3
- [ ] Prometheus e Grafana na VM1 (11.7, PR #19)
- [x] Testar VM1 → VM2:8080 (alvo de produção do Prometheus) (8 dez)
- [ ] Medir a memória com tudo a correr, na VM1 (MLflow + monitorização) e na VM3 (staging + treino): `free -h` e `docker stats --no-stream`
- [ ] Apontar o hostname da VM3 (`hostname`) na tabela da secção 1

### 11.9 Labels da VM3: `staging` e `training` (10 dez)

O runner da VM3 foi instalado com a label `monitoring` porque, na proposta de 5 dez, a monitorização ficaria nessa VM (11.1). A monitorização acabou na VM1, e a VM3 ficou com o staging e o treino. A label deixou de dizer o que a VM faz, por isso passou a haver uma label por função:

| Label | Pedida por |
|---|---|
| `staging` | `02_continuous_deployment.yml`, quando `environment` é `staging` (também quando é chamado pelo `03_staging.yml`) |
| `training` | `docs/workflows/05_training_vm3.yml` (exemplo inativo) |

O **nome** do runner continua a ser `monitoring`: no log de um job aparece `Runner name: 'monitoring'`. Só as labels mudaram, e editam-se em **Settings → Actions → Runners → monitoring** (roda dentada ao lado das labels), sem reinstalar nada na VM.

**Ordem seguida, para nenhum deploy ficar sem runner:**
1. ✅ 10 dez: adicionar `staging` e `training` ao runner, mantendo `monitoring`.
2. ⬜ Trocar `'monitoring'` por `'staging'` no `runs-on` do `02` e fazer merge até ao `main` (o agendamento do `03` corre a versão do `main`).
3. ⬜ Confirmar que um deploy de staging correu no runner `monitoring`.
4. ⬜ Só depois tirar a label `monitoring`. Se fosse tirada antes do passo 2, os jobs de staging ficavam parados em "Waiting for a runner".

**Não pôr a label `monitoring` na VM1** enquanto a VM3 a tiver: um job que a peça podia ir parar a qualquer uma das duas.
