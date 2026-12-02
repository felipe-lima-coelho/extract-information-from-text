"""Léxico e restrições gramaticais do perfil pt-BR 1."""

VERSAO = "pt-BR-1"
SPACY = "3.7.5"
MODELO = "pt_core_news_sm"
VERSAO_MODELO = "3.7.0"
SEMENTE = 0

DECLARATIVOS = frozenset({
    "afirmar", "alegar", "anunciar", "argumentar", "comunicar", "contar",
    "declarar", "dizer", "explicar", "falar", "informar", "noticiar", "relatar",
    "responder", "sustentar",
})
INTERROGATIVOS = frozenset({"indagar", "perguntar", "questionar", "saber", "descobrir"})
PALAVRAS_INTERROGATIVAS = frozenset({
    "como", "onde", "aonde", "quando", "quanto", "qual", "quem", "por que", "se",
})
NEGACAO = frozenset({"não", "nunca", "jamais", "tampouco"})
INCERTEZA = frozenset({"talvez", "possivelmente", "supostamente", "provavelmente"})
QUANTIFICADORES_NEGATIVOS = frozenset({"ninguém", "nada", "nenhum", "nenhuma", "nenhuns", "nenhumas"})
FOCO_RESTRITIVO = frozenset({"apenas", "exclusivamente", "só", "somente", "unicamente"})
MARCADORES_CONDICIONAIS = frozenset({"se", "caso", "contanto", "desde", "salvo"})
CONTROLE_SUJEITO = frozenset({
    "começar", "conseguir", "continuar", "decidir", "dever", "esperar", "ir",
    "ousar", "parar", "poder", "pretender", "prometer", "querer", "tentar",
    "voltar",
})
CONTROLE_OBJETO = frozenset({"aconselhar", "autorizar", "convidar", "obrigar", "persuadir"})
MODAIS = frozenset({"dever", "poder"})

OBJETO_DISTRIBUTIVO = frozenset({
    "adquirir", "aprovar", "avaliar", "comprar", "consertar", "corrigir",
    "descrever", "desenhar", "editar", "enviar", "examinar", "fotografar",
    "identificar", "inspecionar", "ler", "mapear", "medir", "observar",
    "pintar", "publicar", "rejeitar", "revisar", "selecionar", "vender", "visitar",
})
ATRIBUTOS = frozenset({
    "aparência", "atitude", "caráter", "comportamento", "disposição", "estatura",
    "estilo", "expressão", "feição", "gênio", "humor", "personalidade", "porte",
    "semblante", "temperamento", "voz",
})
TER_POR_COPULA = {
    "é": "tem", "são": "têm", "era": "tinha", "eram": "tinham",
    "está": "tem", "estão": "têm", "estava": "tinha", "estavam": "tinham",
}
IDENTIFICADORES = frozenset({
    "apelido", "codinome", "denominação", "identidade", "nome", "pseudônimo", "título",
})
VERBOS_DE_IDENTIFICACAO = DECLARATIVOS | frozenset({
    "confirmar", "divulgar", "identificar", "publicar", "revelar",
})

# O complemento em de nomeia o participante apenas com um destino explícito.
EVENTOS_COM_PARTICIPANTE = {"chegada": "chegou", "retorno": "retornou", "visita": "visitou"}
# Nestes contextos antepostos, o sujeito da oração pode licenciar o participante.
EVENTOS_COM_CONTROLE = {"aparição": "fez", "comparecimento": "teve"}
EVENTOS_NAO_REALIZADOS = frozenset({
    "adiado", "adiar", "agendado", "agendar", "cancelado", "cancelar", "eventual", "futuro",
    "hipotético", "planejado", "planejar", "possível", "previsto", "prever", "provável",
    "proposto", "propor", "suposto", "supor",
})

# Agentes não tipados exigem um núcleo ocupacional e artigo definido contraído.
AGENTES_HUMANOS = frozenset({
    "analista", "arquiteta", "arquiteto", "autora", "autor", "bióloga", "biólogo",
    "cientista", "diretora", "diretor", "editora", "editor", "engenheira",
    "engenheiro", "especialista", "fotógrafa", "fotógrafo", "jornalista",
    "pesquisadora", "pesquisador", "professora", "professor", "técnica", "técnico",
})
UNIDADES_TEMPO = frozenset({
    "ano", "dia", "década", "hora", "mês", "minuto", "semana", "segundo", "século",
})
# Correções da base em particípios irregulares.
LEMAS_PARTICIPIOS = {"feito": "fazer", "lido": "ler", "dito": "dizer", "visto": "ver"}
PRETERITO_IRREGULAR = {
    "dizer": ("disse", "disseram"), "fazer": ("fez", "fizeram"),
    "ler": ("leu", "leram"), "ter": ("teve", "tiveram"),
    "trazer": ("trouxe", "trouxeram"), "ver": ("viu", "viram"),
}
PRESENTE_IRREGULAR = {"ler": ("lê", "leem"), "ver": ("vê", "veem")}


def flexionar(passivo: str, auxiliar: str, plural: bool) -> str | None:
    """Flexiona a alternativa ativa na 3ª pessoa em tempos simples suportados."""
    if auxiliar in {"foi", "foram"} and passivo in PRETERITO_IRREGULAR:
        return PRETERITO_IRREGULAR[passivo][plural]
    if auxiliar in {"é", "são"} and passivo in PRESENTE_IRREGULAR:
        return PRESENTE_IRREGULAR[passivo][plural]
    classe = passivo[-2:]
    if len(passivo) < 3 or classe not in {"ar", "er", "ir"}:
        return None
    if passivo.endswith(("fazer", "dizer", "trazer", "ter", "vir", "pôr", "querer", "poder")):
        return None
    raiz = passivo[:-2]
    if auxiliar in {"foi", "foram"}:
        singular = {"ar": "ou", "er": "eu", "ir": "iu"}[classe]
        return raiz + (classe + "am" if plural else singular)
    if auxiliar in {"é", "são"}:
        if passivo in {"cobrir", "dormir", "fugir", "subir", "tossir"}:
            return None
        singular = "a" if classe == "ar" else "e"
        return raiz + (singular + "m" if plural else singular)
    if auxiliar in {"era", "eram"}:
        singular = "ava" if classe == "ar" else "ia"
        return raiz + (singular + "m" if plural else singular)
    if auxiliar in {"será", "serão"}:
        return passivo + ("ão" if plural else "á")
    return None
