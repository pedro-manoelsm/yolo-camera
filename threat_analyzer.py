import re
import csv
from datetime import datetime
from collections import defaultdict

# ==========================================
# CONFIGURAÇÕES DA HEURÍSTICA DE SEGURANÇA
# ==========================================
ARQUIVO_LOG = "relatório varredura.txt"

# Otimização: 3 minutos de tolerância. Se alguém sair e voltar em menos de 3 min, 
# a máquina junta tudo num único bloco de "Operação Contínua".
TOLERANCIA_MERGE_SEC = 180       

# O que consideramos perigoso de verdade?
TEMPO_SUSPEITO_SEC = 300        # Permaneceu mais de 5 minutos seguidos
MAX_PESSOAS_PERMITIDAS = 2      # Mais de 2 pessoas juntas
HORA_INICIO_MADRUGADA = 22      # A partir das 22h
HORA_FIM_MADRUGADA = 5          # Até as 05h
# ==========================================

def parse_time(time_str):
    """Filtro blindado contra caracteres fantasmas do Windows (\r)"""
    h, m, s = [int(parte.strip()) for parte in time_str.split(":")]
    return h * 3600 + m * 60 + s

def sec_to_time(seconds):
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

def is_horario_restrito(segundos):
    hora = (segundos // 3600) % 24
    if HORA_INICIO_MADRUGADA <= hora or hora <= HORA_FIM_MADRUGADA:
        return True
    return False

def calcular_score_ameaca(incidente):
    score = 0
    flags = []
    
    duracao = incidente["fim"] - incidente["inicio"]
    if duracao == 0: duracao = 1
    
    # 1. Aglomeração (Peso Altíssimo)
    if incidente["max_alvos"] > MAX_PESSOAS_PERMITIDAS:
        score += 60
        flags.append(f"AGLOMERAÇÃO ({incidente['max_alvos']} alvos)")
        
    # 2. Horário de Risco (Peso Alto)
    if is_horario_restrito(incidente["inicio"]):
        score += 50
        flags.append("HORÁRIO RESTRITO (Fora de Expediente)")

    # 3. Permanência Prolongada (Peso Médio)
    if duracao > TEMPO_SUSPEITO_SEC:
        score += 30
        flags.append(f"PERMANÊNCIA LONGA ({duracao//60} min)")

    # 4. Movimentação Suspeita Rápida e Isolada de Madrugada
    if duracao < 60 and is_horario_restrito(incidente["inicio"]):
        score += 20
        flags.append("PASSAGEM RÁPIDA DE MADRUGADA")

    nivel = "ROTINA"
    if score >= 80: nivel = "CRÍTICO"
    elif score >= 30: nivel = "SUSPEITO"
        
    return score, nivel, flags

def executar_auditoria_inteligente():
    try:
        with open(ARQUIVO_LOG, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"Erro: O arquivo '{ARQUIVO_LOG}' não está nesta pasta.")
        return

    padrao = r"⏰ Horário Identificado: \[([\d:]+)\]\s+► ID do Frame: (\d+)\s+► Confiança do Padrão Humano: (\d+)%\s+► Alvos na zona de restrição: (\d+)"
    matches = re.findall(padrao, content)

    if not matches:
        print("Log vazio ou com formato diferente.")
        return

    # Extração de dados limpos
    eventos = [{"segundos": parse_time(m[0]), "conf": int(m[2]), "alvos": int(m[3])} for m in matches]
    
    # MACRO-AGRUPAMENTO
    incidentes = []
    atual = None

    for evt in eventos:
        if atual is None:
            atual = {"inicio": evt["segundos"], "fim": evt["segundos"], "max_conf": evt["conf"], "max_alvos": evt["alvos"]}
        else:
            if evt["segundos"] - atual["fim"] <= TOLERANCIA_MERGE_SEC:
                atual["fim"] = evt["segundos"]
                atual["max_conf"] = max(atual["max_conf"], evt["conf"])
                atual["max_alvos"] = max(atual["max_alvos"], evt["alvos"])
            else:
                incidentes.append(atual)
                atual = {"inicio": evt["segundos"], "fim": evt["segundos"], "max_conf": evt["conf"], "max_alvos": evt["alvos"]}
    if atual: incidentes.append(atual)

    # PROCESSAMENTO DE PONTUAÇÃO
    resultados_analise = []
    mapa_calor = defaultdict(int) # Para o resumo de horários

    for inc in incidentes:
        hora_incidente = inc["inicio"] // 3600
        mapa_calor[hora_incidente] += 1

        score, nivel, flags = calcular_score_ameaca(inc)
        resultados_analise.append({
            "inicio": inc["inicio"],
            "fim": inc["fim"],
            "duracao": max(inc["fim"] - inc["inicio"], 1),
            "max_alvos": inc["max_alvos"],
            "max_conf": inc["max_conf"],
            "score": score,
            "nivel": nivel,
            "flags": flags
        })

    # Ordena do pior incidente para o mais leve
    resultados_analise.sort(key=lambda x: x["score"], reverse=True)

    # ---------------------------------------------------------
    # PAINEL EXECUTIVO (TERMINAL)
    # ---------------------------------------------------------
    print("\n" + "="*75)
    print(" 🛡️  INTELIGÊNCIA FORENSE: PAINEL EXECUTIVO DE AMEAÇAS")
    print("="*75)
    
    # Exibe apenas o TOP 10 mais crítico para não sujar a tela
    top_n = 10
    críticos = [r for r in resultados_analise if r["score"] >= 80]
    suspeitos = [r for r in resultados_analise if 30 <= r["score"] < 80]

    print(f"\n[ ALERTA ] Encontrados {len(críticos)} eventos CRÍTICOS e {len(suspeitos)} eventos SUSPEITOS.\n")
    print(f"--- TOP {top_n} INCIDENTES DE MAIOR RISCO ---")

    for i, r in enumerate(resultados_analise[:top_n], 1):
        if r["nivel"] == "ROTINA": 
            if i == 1: print("Nenhum evento crítico ou suspeito detectado! Apenas movimentação de rotina.")
            break
            
        cor = "\033[91m" if r["nivel"] == "CRÍTICO" else "\033[93m"
        reset = "\033[0m"
        
        motivos = ', '.join(r['flags']) if r['flags'] else 'Comportamento Anômalo'
        
        print(f"{cor}#{i:02d} | SCORE: {r['score']} | {r['nivel']}{reset}")
        print(f"    ⏰ {sec_to_time(r['inicio'])} até {sec_to_time(r['fim'])} (Dur: {r['duracao']}s)")
        print(f"    👥 Picos de pessoas juntas: {r['max_alvos']} | 🚩 Motivo: {motivos}")
        print("-" * 75)

    # Mini Histograma (Mapa de Calor)
    print("\n📊 MAPA DE CALOR (Movimentação por Hora):")
    for hora in sorted(mapa_calor.keys()):
        qtd = mapa_calor[hora]
        barra = "█" * min(qtd, 20) + ("+" if qtd > 20 else "")
        print(f"    {hora:02d}h: {barra} ({qtd} blocos de operação)")

    # ---------------------------------------------------------
    # EXPORTAÇÃO SILENCIOSA PARA AUDITORIA (CSV)
    # ---------------------------------------------------------
    csv_filename = "auditoria_filtrada.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["Hora Inicio", "Hora Fim", "Duracao (s)", "Nivel", "Score", "Pessoas Max", "Confianca IA (%)", "Motivos"])
        
        # Exporta por ordem cronológica no CSV
        resultados_cronologicos = sorted(resultados_analise, key=lambda x: x["inicio"])
        for r in resultados_cronologicos:
            # Exporta tudo, exceto o que for apenas 1 pessoa passando muito rápido de dia (ruído inútil)
            if r["nivel"] != "ROTINA" or r["duracao"] > 60:
                flags_str = ", ".join(r["flags"])
                writer.writerow([
                    sec_to_time(r["inicio"]), sec_to_time(r["fim"]), r["duracao"], 
                    r["nivel"], r["score"], r["max_alvos"], r["max_conf"], flags_str
                ])

    print("\n" + "="*75)
    print(f"✅ Análise concluída! Os registros validados foram salvos em: '{csv_filename}'")
    print("="*75 + "\n")

if __name__ == "__main__":
    executar_auditoria_inteligente()