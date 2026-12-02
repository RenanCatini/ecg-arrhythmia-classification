import re
from pathlib import Path

import wfdb
from wfdb import processing
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, filtfilt, iirnotch, resample_poly
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent.parent


def butterworth_passa_alta(sinal, fs=257, freq_corte=0.43, ordem=5):
    """Aplica filtro passa-alta Butterworth fase zero no sinal de ECG."""
    nyquist = 0.5 * fs
    corte = freq_corte / nyquist
    sos = butter(ordem, corte, btype="highpass", output="sos")
    sinal_filtrado = sosfiltfilt(sos, sinal)
    return sinal_filtrado


def filtro_notch(sinal, fs=257, freq_rejeicao=50.0, Q=30.0):
    """Aplica filtro Notch (rejeita-faixa) IIR fase zero no sinal."""
    b, a = iirnotch(w0=freq_rejeicao, Q=Q, fs=fs)
    sinal_filtrado = filtfilt(b, a, sinal)
    return sinal_filtrado


def carregar_mapa_pacientes(caminho_txt):
    """Mapeia cada registro (I01..I75) para seu paciente real (INCART_P01..INCART_P32)."""
    mapa = {}
    paciente_atual = None
    for linha in Path(caminho_txt).read_text(encoding="utf-8").splitlines():
        s = linha.strip()
        if not s:
            continue
        m = re.match(r"^patient\s+(\d+)$", s, flags=re.IGNORECASE)
        if m:
            paciente_atual = f"INCART_P{int(m.group(1)):02d}"
        elif re.match(r"^I\d{2}(\s+I\d{2})*$", s):
            for reg in s.split():
                mapa[reg] = paciente_atual
    return mapa


def processamento():
    FS_ORIG = 257
    FS_ALVO = 360
    PRE_R = 100
    POST_R = 200

    # Mapa para renomear classes dos batimentos
    mapa_aami = {
        # Normais
        'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N', '.': 'N',

        # Classe S
        'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',

        # Classe V
        'V': 'V', '!': 'V', 'E': 'V',

        # Classe F
        'F': 'F',

        # Classe Q
        '/': 'Q', 'f': 'Q', 'Q': 'Q'
    }

    raw_dir = BASE_DIR / "database" / "raw_incart"
    mapa_pacientes = carregar_mapa_pacientes(raw_dir / "files-patients-diagnoses.txt")
    REGISTROS = [f"I{i:02d}" for i in range(1, 76)]

    # Onde os batimentos tratados ficarão salvos antes de converter para pandas
    dados_finais = []

    for registro in tqdm(REGISTROS, desc='Processando Exames INCART'):
        try:
            # ----------------------- LEITURA DO SINAL -----------------------
            caminho = str(raw_dir / registro)
            sinal_atual = wfdb.rdrecord(caminho)
            anotacao_atual = wfdb.rdann(caminho, 'atr')

            canais = sinal_atual.sig_name
            paciente_id = mapa_pacientes[registro]

            # Escolher a derivação II
            if 'II' in canais:
                indice_canal = canais.index('II')
            else:
                print(f'Registro {registro} não possui II!')
                continue

            # Pegar o sinal do exame com o canal correto
            ecg_bruto = sinal_atual.p_signal[:, indice_canal]

            #--------------------- FILTRAR RUÍDOS (257 Hz) --------------------
            # Filtro passa-alta para filtrar valores menores que 0.43Hz
            ecg_filtrado_1 = butterworth_passa_alta(ecg_bruto, fs=FS_ORIG, freq_corte=0.43, ordem=5)

            # Filtros rejeita-faixa para retirar linha de energia de 50Hz e 100Hz (< Nyquist 128.5Hz)
            ecg_filtrado_2 = filtro_notch(ecg_filtrado_1, fs=FS_ORIG, freq_rejeicao=50.0, Q=30.0)
            ecg_filtrado_3 = filtro_notch(ecg_filtrado_2, fs=FS_ORIG, freq_rejeicao=100.0, Q=30.0)

            #--------------------- REAMOSTRAR PARA 360 Hz --------------------
            ecg_filtrado_final = resample_poly(ecg_filtrado_3, up=FS_ALVO, down=FS_ORIG)

            #--------------------- ENCONTRAR PICOS R --------------------
            # Encontrar com algoritmo xqrs em 360 Hz
            indices_picos = processing.xqrs_detect(sig=ecg_filtrado_final, fs=FS_ALVO, verbose=False)

            # Reescalar anotações AAMI válidas de 257 Hz para 360 Hz
            simbolos_aami = pd.Series(anotacao_atual.symbol).map(mapa_aami)
            mask_validos = simbolos_aami.notna().to_numpy()
            picos_reais = np.round(anotacao_atual.sample[mask_validos] * (FS_ALVO / FS_ORIG)).astype(int)
            classes_reais = simbolos_aami.to_numpy()[mask_validos]
            tolerancia = int(0.02 * FS_ALVO)    # Tolerancia de 14 pontos (±7)

            #--------------------- INTERVALOS RR's --------------------
            vetor_rr = np.diff(indices_picos) / FS_ALVO
            rr_medio = np.mean(vetor_rr)

            #------------------- EXTRAIR BATIMENTOS -------------------
            total_amostras = len(ecg_filtrado_final)

            # Descarta os primeiros e ultimos batimentos
            for i in range(1, len(indices_picos) - 1):
                pico = indices_picos[i]

                # Encontra o pico real mais proximo
                idx_proximo = np.argmin(np.abs(picos_reais - pico))
                pico_real_proximo = picos_reais[idx_proximo]

                # Se for distante, pula
                if abs(pico_real_proximo - pico) > tolerancia:
                    continue

                classe = classes_reais[idx_proximo]

                # Encontrar intervalo RR anterior e posterior do batimento
                rr_pre = (pico - indices_picos[i - 1]) / FS_ALVO
                rr_pos = (indices_picos[i + 1] - pico) / FS_ALVO
                rr_pre_relativo = rr_pre / rr_medio
                rr_pos_relativo = rr_pos / rr_medio

                # Intervalos do batimento
                inicio = pico - PRE_R
                fim    = pico + POST_R

                # Evitar erros de continuidade
                if inicio < 0 or fim > total_amostras:
                    continue

                # Separar batimento: 100 pontos antes de R, e 200 pontos depois
                segmento = ecg_filtrado_final[inicio:fim]

                # Calcular estatisticas do batimento (norma L2 e RMS corrigidos)
                media_atual = np.mean(segmento)
                desvio_atual = np.std(segmento)
                soma_quadratica_atual = np.sum(segmento**2)
                norma_atual = np.sqrt(soma_quadratica_atual)
                rms_atual = np.sqrt(np.mean(segmento**2))
                magnetude_atual = np.max(np.abs(segmento))

                # Salvar tudo em uma lista com as informações: registro, paciente_id, segmento, RR's, estatísticas e classe
                linha = [registro, paciente_id] + list(segmento) + [
                    rr_pre, rr_pos, rr_pre_relativo, rr_pos_relativo,
                    media_atual, desvio_atual, soma_quadratica_atual,
                    norma_atual, rms_atual, magnetude_atual, classe
                ]
                dados_finais.append(linha)

        except FileNotFoundError:
            tqdm.write(f"Arquivo {registro} não existe!")
        except Exception as e:
            tqdm.write(f"Erro ao ler {registro}: {e}")

    # ---------------- Salvar informações dos batimentos ----------------
    colunas_pontos = [f'ponto_{pontos}' for pontos in range(0, 300)]

    colunas_infos = [
        "rr_pre", "rr_pos", "rr_pre_relativo", "rr_pos_relativo",
        "media_atual", "desvio_atual", "soma_quadratica_atual", "norma_atual",
        "rms_atual", "magnetude_atual", "padrao_aami"
    ]

    todas_colunas = ['registro', 'paciente_id'] + colunas_pontos + colunas_infos

    # Criar df
    df = pd.DataFrame(dados_finais, columns=todas_colunas)

    return df


if __name__ == "__main__":
    print("Executando processamento INCART...")
    ecgs = processamento()

    # Toda a base INCART é validação externa (teste)
    ecgs['tipo'] = 'teste'

    # Salvar em um CSV no caminho correto
    caminho_saida = BASE_DIR / "database" / "processed" / "Dados_Arritmia_INCART.csv"
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    ecgs.to_csv(caminho_saida, index=False)
    print('Dados tratados INCART exportados com sucesso!')
