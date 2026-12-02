"""Análise de orações, quadros e projeção determinística de triplas."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.language import Language
    from spacy.tokens import Span, Token

from . import perfil
from .arvore import conector, coordenados, dep, filhos, preposicao, renderizar, sem_preposicao, subarvore


@dataclass(frozen=True)
class Tripla:
    subject: str
    relation: str
    object: str


@dataclass(frozen=True)
class Argumento:
    papel: str
    inicio: int
    alternativas: tuple[str, ...]
    oracao_declarada: int | None = None


@dataclass(frozen=True)
class Origem:
    predicado: int
    fim_predicado: int
    regra: str
    escopo: str
    governador: int | None
    complemento: int | None


@dataclass(frozen=True)
class Quadro:
    sujeitos: tuple[str, ...]
    relacao: str
    argumentos: tuple[Argumento, ...]
    contexto: tuple[str, ...]
    origem: Origem


_SUJEITOS = ("nsubj", "csubj")
_FOCO = ("ccomp", "xcomp", "obj", "iobj", "obl")
_NOMINAIS = {"NOUN", "PROPN", "PRON"}
_SEM_COORDENACAO = frozenset({"cc", "conj"})


def normalizar(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = re.sub(r"[\ud800-\udfff]", "\ufffd", texto)
    return unicodedata.normalize("NFC", texto)


@lru_cache(maxsize=1)
def _carregar_modelo() -> Language:
    try:
        import spacy

        if spacy.__version__ != perfil.SPACY:
            raise RuntimeError(f"Instale spaCy {perfil.SPACY} com pip install -r requirements.txt.")
        spacy.require_cpu()
        spacy.util.fix_random_seed(perfil.SEMENTE)
        modelo = spacy.load(perfil.MODELO, exclude=["ner"])
    except (ImportError, OSError) as erro:
        raise RuntimeError("Instale o analisador com pip install -r requirements.txt.") from erro
    if modelo.meta.get("version") != perfil.VERSAO_MODELO:
        raise RuntimeError(f"Instale {perfil.MODELO} {perfil.VERSAO_MODELO} com pip install -r requirements.txt.")
    return modelo


class Extrator:
    """Extrator pt-BR. A inicialização exige as versões fixadas em requirements.txt."""

    def __init__(self) -> None:
        self._modelo = _carregar_modelo()

    def quadros(self, texto: str) -> tuple[Quadro, ...]:
        texto = normalizar(texto)
        if not texto.strip():
            return ()
        # O limite padrão protege pipelines com vetores grandes/NER, aqui excluído.
        # Processar o documento completo preserva as fronteiras do analisador.
        entrada = texto if len(texto) <= self._modelo.max_length else self._modelo.tokenizer(texto)
        doc = self._modelo(entrada)
        quadros = []
        anteriores: tuple[Token, ...] = ()
        for sentenca in doc.sents:
            analise = _Sentenca(sentenca, anteriores)
            quadros.extend(analise.quadros())
            anteriores = analise.mencoes
        return tuple(quadros)

    def extrair(self, texto: str) -> tuple[Tripla, ...]:
        return projetar(self.quadros(texto))

    def jsonl(self, texto: str) -> str:
        return "".join(
            json.dumps(
                {"subject": tripla.subject, "relation": tripla.relation, "object": tripla.object},
                ensure_ascii=False, separators=(",", ":"),
            ) + "\n"
            for tripla in self.extrair(texto)
        )


class _Sentenca:
    def __init__(self, sentenca: Span, anteriores: tuple[Token, ...]) -> None:
        self.sentenca = sentenca
        self.anteriores = anteriores
        self.mencoes = tuple(token for token in sentenca if (
            token.pos_ in {"NOUN", "PROPN"} and dep(token) in {"nsubj", "obj", "iobj"}
        ))
        self.pergunta = any(token.text == "?" and token.head == sentenca.root for token in sentenca)
        self.oracoes = tuple(token for token in sentenca if (
            dep(token) in {"ROOT", "conj", "ccomp", "xcomp", "advcl", "csubj", "parataxis"}
            and (token.pos_ in {"VERB", "AUX"} or self._copula(token))
        ))
        self.grupos: dict[int, list[Token]] = defaultdict(list)
        for token in self.oracoes:
            if dep(token) == "conj":
                self.grupos[self._pai_coordenado(token).i].append(token)

    @staticmethod
    def _copula(token: Token) -> tuple[Token, ...]:
        copula = filhos(token, "cop")
        if copula or dep(token) != "conj" or token.pos_ not in {"ADJ", "NOUN", "PROPN"}:
            return copula
        return filhos(token.head, "cop")

    def _pai_coordenado(self, token: Token) -> Token:
        pai = token.head
        # O modelo pode coordenar a segunda oração relatada com o verbo de fala.
        if dep(token) == "conj" and pai.lemma_ in perfil.DECLARATIVOS and conector(token) in {"e", "ou"}:
            complemento = [filho for filho in filhos(pai, "ccomp") if filho.i < token.i]
            if complemento and not filhos(token, *_SUJEITOS):
                return complemento[-1]
        return pai

    def _grupo(self, token: Token) -> list[Token]:
        return self.grupos.get(token.i, [])

    @staticmethod
    def _qualificadores(token: Token) -> tuple[Token, ...]:
        return tuple(filho for filho in filhos(token, "advmod") if (
            filho.lower_ in perfil.NEGACAO or filho.lower_ in perfil.INCERTEZA
        ))

    def _indireta(self, token: Token) -> bool:
        pai = token.head
        if dep(token) not in {"ccomp", "advcl"} or pai.lemma_ not in perfil.INTERROGATIVOS | perfil.DECLARATIVOS:
            return False
        palavras = {
            parte.lower_ for parte in subarvore(token, cortar_dep=frozenset({"advcl", "acl", "ccomp", "xcomp", "conj"}))
            if parte.i < token.i and dep(parte) in {"advmod", "mark", "obj", "obl", "det", "nsubj"}
        }
        return bool(palavras & perfil.PALAVRAS_INTERROGATIVAS)

    def _opaca(self, token: Token) -> bool:
        grupo = self._grupo(token)
        return bool(grupo) and (
            any(conector(parte) not in {"e", "mas", "porém"} for parte in grupo)
            or any(qualificador.lower_ in perfil.NEGACAO for qualificador in self._qualificadores(token))
        )

    def _escopo(self, token: Token) -> tuple[str, Token | None, Token | None]:
        if self.pergunta:
            return "pergunta", self.sentenca.root, None
        atual = token
        atribuidor = None
        complemento = None
        while True:
            papel = dep(atual)
            pai = self._pai_coordenado(atual)
            if pai == atual or papel == "ROOT":
                return ("relato", atribuidor, complemento) if atribuidor is not None else ("principal", None, None)
            if papel == "conj" and self._opaca(pai):
                return "coordenação", pai, None
            if self._indireta(atual):
                return "pergunta", pai, None
            if papel == "ccomp":
                if pai.lemma_ not in perfil.DECLARATIVOS or self._qualificadores(pai) or self._opaca(pai):
                    return "subordinada", pai, None
                if atribuidor is None:
                    atribuidor = pai
                    complemento = atual
            elif papel in {"advcl", "csubj", "xcomp"}:
                return ("controle" if papel == "xcomp" else "subordinada", pai, None)
            elif papel != "conj":
                return "subordinada", pai, None
            atual = pai

    def _sujeito(self, token: Token) -> Token | None:
        atual = token
        while True:
            sujeitos = filhos(atual, *_SUJEITOS)
            if len(sujeitos) == 1:
                return sujeitos[0]
            if sujeitos or atual.head == atual:
                return None
            if dep(atual) == "conj":
                atual = self._pai_coordenado(atual)
            elif dep(atual) == "xcomp" and atual.head.lemma_ in perfil.CONTROLE_SUJEITO:
                atual = atual.head
            elif dep(atual) == "xcomp" and atual.head.lemma_ in perfil.CONTROLE_OBJETO:
                objetos = filhos(atual.head, "obj")
                return objetos[0] if len(objetos) == 1 else None
            else:
                return None

    def _referente(self, token: Token) -> Token:
        if token.lower_ not in {"ele", "ela", "eles", "elas"}:
            return token
        tracos = ("Gender", "Number")
        candidatos = {}
        for mencao in (*self.anteriores, *self.mencoes):
            if mencao.i >= token.i or mencao.head == token.head or len(coordenados(mencao)) > 1:
                continue
            if any(
                mencao.morph.get(traco) and mencao.morph.get(traco) != token.morph.get(traco)
                for traco in tracos
            ):
                continue
            candidatos[renderizar(subarvore(mencao)).casefold()] = mencao
        if len(candidatos) == 1:
            candidato = next(iter(candidatos.values()))
            if all(candidato.morph.get(traco) == token.morph.get(traco) for traco in tracos):
                return candidato
        return token

    def _frase(self, token: Token, *, cortar_dep: frozenset[str] = frozenset()) -> str:
        return renderizar(subarvore(token, cortar_dep=cortar_dep))

    def _sujeitos(self, sujeito: Token) -> tuple[str, ...]:
        return (self._frase(self._referente(sujeito)),)

    def _os_argumentos(self, token: Token, *, excluir: frozenset[int] = frozenset()) -> tuple[Argumento, ...]:
        argumentos = []
        for filho in filhos(token):
            papel = dep(filho)
            if filho.i in excluir:
                continue
            if self._indireta(filho):
                papel = "ccomp"
            if papel not in _FOCO or filho.pos_ == "DET":
                continue
            declarada = None
            if papel in {"ccomp", "xcomp"}:
                partes = subarvore(filho, cortar_dep=frozenset({"cc"}) if self._indireta(filho) else frozenset())
                extras = self._grupo(filho)
                if extras:
                    partes += tuple(parte for extra in extras for parte in subarvore(extra))
                alternativas = (renderizar(partes),)
                if papel == "ccomp" and token.lemma_ in perfil.DECLARATIVOS and not self._indireta(filho):
                    declarada = filho.idx
            else:
                grupo = coordenados(filho)
                if (
                    papel == "obj" and token.lemma_ in perfil.OBJETO_DISTRIBUTIVO
                    and len(grupo) > 1 and all(conector(parte) == "e" for parte in grupo[1:])
                    and not self._qualificadores(token)
                ):
                    alternativas = tuple(
                        self._frase(parte, cortar_dep=_SEM_COORDENACAO) for parte in grupo
                    )
                else:
                    alternativas = (self._frase(filho),)
            argumentos.append(Argumento(papel, filho.idx, alternativas, declarada))
        return tuple(sorted(argumentos, key=lambda arg: (_FOCO.index(arg.papel), arg.inicio)))

    def _contexto(self, token: Token, argumentos: tuple[Argumento, ...]) -> tuple[str, ...]:
        argumentos_usados = {arg.inicio for arg in argumentos}
        return tuple(
            renderizar(subarvore(filho), minuscula_inicial=True)
            for filho in filhos(token, "advmod", "advcl", "obl")
            if filho.idx not in argumentos_usados and filho not in self._qualificadores(token)
        )

    def _origem(self, token: Token, regra: str) -> Origem:
        escopo, governador, complemento = self._escopo(token)
        return Origem(
            token.idx, token.idx + len(token), regra, escopo,
            governador.idx if governador is not None else None,
            complemento.idx if complemento is not None else None,
        )

    def _quadro_verbal(self, token: Token, sujeito: Token) -> list[Quadro]:
        sujeitos = self._sujeitos(sujeito)
        auxiliares = filhos(token, "aux")
        particulas = tuple(
            filho for filho in filhos(token, "expl", "mark")
            if dep(filho) == "expl" or filho.pos_ == "PART"
        )
        qualificadores = self._qualificadores(token)
        partes_relacao = (*auxiliares, *particulas, *qualificadores, token)
        relacao = renderizar(partes_relacao)
        if self._opaca(token):
            cortes = frozenset(parte.i for parte in (sujeito, *partes_relacao, *filhos(token, "mark", "cc")))
            partes = tuple(
                parte for filho in filhos(token) if filho.i not in cortes for parte in subarvore(filho, cortar=cortes)
            )
            partes += tuple(parte for extra in self._grupo(token) for parte in subarvore(extra))
            argumento = Argumento("coordenação", token.idx, (renderizar(partes),))
            return [Quadro(sujeitos, relacao, (argumento,), (), self._origem(token, "coordenação"))]
        argumentos = self._os_argumentos(token)
        contexto = self._contexto(token, argumentos)
        passivos = filhos(token, "aux:pass")
        if passivos or sujeito.dep_ == "nsubj:pass":
            quadros = [Quadro(sujeitos, relacao, argumentos, contexto, self._origem(token, "passiva"))]
            alternativa = self._voz_ativa(token, sujeito, passivos, qualificadores)
            if alternativa is not None:
                quadros.append(alternativa)
            return quadros
        subordinadas = filhos(token, "xcomp")
        if token.lemma_ in perfil.MODAIS and len(argumentos) == len(subordinadas) == 1:
            subordinada = subordinadas[0]
            if not filhos(subordinada, *_SUJEITOS, "mark") and len(coordenados(subordinada)) == 1:
                copula = self._copula(subordinada)
                complemento = (
                    self._quadro_copular(subordinada, sujeito, copula) if copula
                    else self._quadro_verbal(subordinada, sujeito)
                )[0]
                relacao = " ".join((relacao, complemento.relacao))
                return [Quadro(
                    sujeitos, relacao, complemento.argumentos, (*contexto, *complemento.contexto),
                    self._origem(token, "modal"),
                )]
        if argumentos and argumentos[0].papel != "obl":
            obliquos = {filho.idx: filho for filho in filhos(token, "obl")}
            adjuntos = tuple(
                arg for arg in argumentos if arg.papel == "obl"
                and (
                    obliquos[arg.inicio].i < sujeito.i
                    or preposicao(obliquos[arg.inicio]) in {"durante", "após", "desde"}
                )
            )
            if adjuntos:
                contexto = self._contexto(token, tuple(arg for arg in argumentos if arg not in adjuntos))
                argumentos = tuple(arg for arg in argumentos if arg not in adjuntos)
        return [Quadro(sujeitos, relacao, argumentos, contexto, self._origem(token, "verbo"))]

    def _voz_ativa(
        self, token: Token, paciente: Token, passivos: tuple[Token, ...], qualificadores: tuple[Token, ...],
    ) -> Quadro | None:
        agentes = tuple(filho for filho in filhos(token, "obl") if (
            preposicao(filho) == "por" and filho.lemma_ not in perfil.UNIDADES_TEMPO
            and not filhos(filho, "nummod") and (
                filho.dep_ == "obl:agent" or (
                    filho.lemma_ in perfil.AGENTES_HUMANOS
                    and any(caso.lower_ in {"pelo", "pelos", "pela", "pelas"} for caso in filhos(filho, "case"))
                )
            )
        ))
        if len(passivos) != 1 or len(agentes) != 1 or len(filhos(token, "aux")) != 1:
            return None
        agente = agentes[0]
        numero = agente.morph.get("Number")
        if (
            not numero or len(coordenados(agente)) != 1
            or agente.pos_ not in {"NOUN", "PROPN"} or len(coordenados(paciente)) != 1
        ):
            return None
        forma = token.lower_.rstrip("s")
        lema = perfil.LEMAS_PARTICIPIOS.get(forma[:-1] + "o", token.lemma_.lower())
        verbo = perfil.flexionar(lema, passivos[0].lower_, numero == ["Plur"])
        if not verbo:
            return None
        sujeito = sem_preposicao(agente)
        paciente_texto = renderizar(subarvore(paciente), minuscula_inicial=True)
        argumento = Argumento("obj", paciente.idx, (paciente_texto,))
        outros = self._os_argumentos(token, excluir=frozenset({agente.i}))
        contexto = self._contexto(token, (Argumento("obl", agente.idx, ()), *outros))
        relacao = " ".join([renderizar(qualificadores), verbo]).strip()
        return Quadro((sujeito,), relacao, (argumento, *outros), contexto, self._origem(token, "ativa da passiva"))

    def _quadro_copular(self, token: Token, sujeito: Token, copula: tuple[Token, ...]) -> list[Quadro]:
        sujeitos = self._sujeitos(sujeito)
        qualificadores = self._qualificadores(token)
        palavras_relacao = (*copula, *filhos(token, "aux"), *qualificadores)
        relacao = renderizar(palavras_relacao)
        atributo = self._atributo(token, sujeito, copula)
        cortes = frozenset(
            filho.i for filho in (*palavras_relacao, *filhos(token, *_SUJEITOS, "mark", "cc"))
        )
        if not self._opaca(token):
            cortes |= frozenset(filho.i for filho in self._grupo(token))
        if atributo is not None:
            cortes |= frozenset({atributo[0].i})
        predicativo = renderizar(subarvore(token, cortar=cortes))
        argumento = Argumento("predicativo", token.idx, (predicativo,))
        quadros = [Quadro(sujeitos, relacao, (argumento,), (), self._origem(token, "cópula"))]
        if atributo is not None:
            propriedade, ter = atributo
            argumento = Argumento("obj", propriedade.idx, (sem_preposicao(propriedade),))
            quadros.append(Quadro(sujeitos, ter, (argumento,), (), self._origem(token, "atributo com")))
        return quadros

    def _atributo(self, token: Token, sujeito: Token, copula: tuple[Token, ...]) -> tuple[Token, str] | None:
        if (
            token.pos_ != "ADJ" or self._qualificadores(token) or self._opaca(token)
            or self._escopo(token)[0] not in {"principal", "relato"}
        ):
            return None
        ter = perfil.TER_POR_COPULA.get(copula[0].lower_)
        if not ter or sujeito.pos_ not in _NOMINAIS:
            return None
        for filho in filhos(token, "obl"):
            if (
                filho.lemma_ in perfil.ATRIBUTOS and preposicao(filho) == "com"
                and filhos(filho, "amod", "nmod") and not filhos(filho, "conj")
            ):
                return filho, ter
        return None

    def _nominais(self) -> list[Quadro]:
        quadros = []
        for nome in self.sentenca:
            if nome.pos_ == "PROPN" and dep(nome) == "appos" and nome.i and nome.nbor(-1).text == ":":
                identificador = nome.head
                while dep(identificador) == "nmod" and identificador.lemma_.lower() not in perfil.IDENTIFICADORES:
                    identificador = identificador.head
                if identificador.pos_ != "NOUN" or identificador.lemma_.lower() not in perfil.IDENTIFICADORES:
                    continue
                if not all(parte.pos_ in {"PROPN", "ADP", "DET", "PUNCT"} for parte in subarvore(nome)):
                    continue
                sujeito = renderizar(subarvore(identificador, cortar=frozenset({nome.i})))
                predicado = identificador.head
                if (
                    self._qualificadores(predicado) or self._opaca(predicado)
                    or (predicado != identificador and predicado.lemma_ not in perfil.VERBOS_DE_IDENTIFICACAO)
                ):
                    continue
                argumento = Argumento("predicativo", nome.idx, (self._frase(nome),))
                relacao = "são" if identificador.morph.get("Number") == ["Plur"] else "é"
                origem_predicado = predicado if predicado in self.oracoes else identificador
                quadros.append(Quadro(
                    (sujeito,), relacao, (argumento,), (), self._origem(origem_predicado, "aposição identificadora"),
                ))
        return quadros

    def _eventos(self, token: Token, sujeito: Token) -> list[Quadro]:
        quadros = []
        for evento in filhos(token, "obl"):
            lema = evento.lemma_.lower()
            marcadores = {"a", "em", "para"}
            complementos = filhos(evento, "nmod")
            destinos = [filho for filho in complementos if preposicao(filho) in marcadores]
            participantes = [filho for filho in complementos if preposicao(filho) == "de"]
            if len(destinos) != 1 or self._opaca(token) or self._qualificadores(token):
                continue
            figura = destinos[0]
            if lema in perfil.EVENTOS_COM_PARTICIPANTE and len(participantes) == 1:
                nome = sem_preposicao(participantes[0])
                # O perfil oferece somente a forma singular para esses eventos.
                if participantes[0].morph.get("Number") != ["Sing"] or filhos(participantes[0], "conj"):
                    continue
                relacao = perfil.EVENTOS_COM_PARTICIPANTE[lema]
                destino = sem_preposicao(figura) if lema == "visita" else self._frase(figura)
                argumento = Argumento("destino", figura.idx, (destino,))
            elif (
                lema in perfil.EVENTOS_COM_CONTROLE and not participantes and evento.i < sujeito.i
                and preposicao(evento) == "em" and token.lemma_ in perfil.DECLARATIVOS
                and sujeito.morph.get("Number") == ["Sing"] and len(coordenados(sujeito)) == 1
            ):
                nome = self._frase(sujeito)
                relacao = perfil.EVENTOS_COM_CONTROLE[lema]
                objeto = sem_preposicao(evento, preservar_artigo=False)
                if not filhos(evento, "det"):
                    artigo = "uma" if evento.morph.get("Gender") == ["Fem"] else "um"
                    objeto = artigo + " " + objeto
                argumento = Argumento("evento", evento.idx, (objeto,))
            else:
                continue
            quadros.append(Quadro((nome,), relacao, (argumento,), (), self._origem(token, "evento nominal")))
        return quadros

    def quadros(self) -> list[Quadro]:
        quadros = []
        for token in self.oracoes:
            sujeito = self._sujeito(token)
            if sujeito is None:
                continue
            copula = self._copula(token)
            if copula:
                quadros.extend(self._quadro_copular(token, sujeito, copula))
            else:
                quadros.extend(self._quadro_verbal(token, sujeito))
            quadros.extend(self._eventos(token, sujeito))
        quadros.extend(self._nominais())
        return sorted(quadros, key=lambda quadro: quadro.origem.predicado)


def projetar(quadros: tuple[Quadro, ...]) -> tuple[Tripla, ...]:
    """Projeta somente cláusulas principais e conteúdo declarativo atribuído."""
    atribuicoes = defaultdict(list)
    projetaveis = [quadro for quadro in quadros if quadro.origem.escopo in {"principal", "relato"}]
    for quadro in projetaveis:
        if quadro.origem.escopo == "relato":
            chave = (quadro.origem.governador, quadro.origem.complemento)
            atribuicoes[chave].append(quadro)

    def linhas(quadro: Quadro, *, expandir_relato: bool = True):
        relacao = " ".join((quadro.relacao, *quadro.contexto))
        lista = []
        for arg in quadro.argumentos:
            alternativas = arg.alternativas
            if expandir_relato and arg.oracao_declarada is not None:
                declaradas = atribuicoes[quadro.origem.predicado, arg.oracao_declarada]
                if len(declaradas) > 1 and all(
                    q.origem.regra in {"verbo", "modal", "cópula", "atributo com"} for q in declaradas
                ):
                    alternativas = tuple(
                        "que " + " ".join(parte for parte in (s, r, o) if parte)
                        for declarada in declaradas
                        for s, r, o in linhas(declarada, expandir_relato=False)
                    )
            lista.append(alternativas)
        for sujeito in quadro.sujeitos:
            for valores in product(*lista):
                yield sujeito, relacao, " ".join(valores)

    return tuple(dict.fromkeys(
        Tripla(sujeito, relacao, objeto)
        for quadro in projetaveis
        for sujeito, relacao, objeto in linhas(quadro)
        if sujeito and relacao and objeto
    ))
