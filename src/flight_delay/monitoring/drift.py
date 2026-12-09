# Drift dos dados de entrada: PSI (Population Stability Index) de uma variável numérica 
# (Mesma definição do notebook L07)
import numpy as np

EPS = 1e-4  # evita log(0) e divisões por zero em intervalos vazios
 
def psi(reference, current, bins=10):
    # Compara a distribuição atual com a de referência (treino). 0 = igual 
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    # intervalos = decis da referência; valores fora dela ficam nos extremos
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # referência constante: não há intervalos
        return float("nan")
    ref_share = np.histogram(np.clip(reference, edges[0], edges[-1]), edges)[0] / len(reference)
    cur_share = np.histogram(np.clip(current, edges[0], edges[-1]), edges)[0] / len(current)
    return _psi_from_shares(ref_share, cur_share)


def _psi_from_shares(ref_share, cur_share):
    ref_share, cur_share = np.clip(ref_share, EPS, None), np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_categories(reference, current, rare=0.005):
    # PSI de uma variável de texto (companhia, origem) a partir das contagens por valor (pandas Series).
    # Valores com menos de `rare` dos voos nas duas janelas juntam-se em «outros» (ruído);
    # um valor novo com peso aparece sozinho e faz o PSI subir.
    if reference.sum() == 0 or current.sum() == 0:
        return float("nan")
    ref, cur = (reference / reference.sum()).align(current / current.sum(), fill_value=0.0)
    small = (ref < rare) & (cur < rare)
    return _psi_from_shares(np.append(ref[~small], ref[small].sum()), np.append(cur[~small], cur[small].sum()))
 
def psi_level(value):
    # Leitura habitual do PSI: <0,1 estável; 0,1-0,25 moderado; >0,25 grande 
    if np.isnan(value):
        return "desconhecido"
    return "estável" if value < 0.1 else "moderado" if value <= 0.25 else "grande"
