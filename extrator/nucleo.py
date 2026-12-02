"""Análise de orações, quadros e projeção determinística de triplas."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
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
            token.pos_ in {"NOUN", "PROPN"} and dep(token) not in {"appos", "compound", "fixed", "flat"}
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

    @staticmethod
    def _foco_restritivo(token: Token) -> tuple[Token, ...]:
        return tuple(filho for filho in filhos(token, "advmod") if filho.lower_ in perfil.FOCO_RESTRITIVO)

    def _indireta(self, token: Token) -> bool:
        pai = token.head
        papel = dep(token)
        if papel == "advcl":
            if pai.lemma_ not in perfil.INTERROGATIVOS or token.left_edge.i <= pai.i:
                return False
            if token.left_edge.i and token.left_edge.nbor(-1).text in {",", ";", ":"}:
                return False
        elif papel != "ccomp" or pai.lemma_ not in perfil.INTERROGATIVOS | perfil.DECLARATIVOS:
            return False
        partes = tuple(
            parte for parte in subarvore(token, cortar_dep=frozenset({"advcl", "acl", "ccomp", "xcomp", "conj"}))
            if parte.i < token.i and dep(parte) in {"advmod", "case", "mark", "obj", "obl", "det", "nsubj"}
        )
        if any(parte.lower_ in perfil.PALAVRAS_INTERROGATIVAS for parte in partes):
            return True
        return any(
            antes.lower_ == "por" and depois.lower_ == "que" and antes.i + 1 == depois.i
            for antes, depois in zip(partes, partes[1:])
        )

    def _e_condicao(self, adjunto: Token) -> bool:
        return (
            not self._indireta(adjunto)
            and any(marcador.lower_ in perfil.MARCADORES_CONDICIONAIS for marcador in filhos(adjunto, "mark"))
        )

    def _condicoes(self, token: Token) -> tuple[Token, ...]:
        condicoes = [adjunto for adjunto in filhos(token, "advcl") if self._e_condicao(adjunto)]
        # Uma condição entre o verbo e o marcador do complemento modifica
        # o relato. O analisador pode ligá-la ao núcleo da oração encaixada.
        for complemento in filhos(token, "ccomp"):
            marcadores = filhos(complemento, "mark")
            if marcadores:
                condicoes.extend(
                    adjunto for adjunto in filhos(complemento, "advcl")
                    if adjunto.right_edge.i < marcadores[0].i and self._e_condicao(adjunto)
                )
        return tuple(condicoes)

    def _restringe_afirmacao(self, token: Token) -> bool:
        cadeia = (token, *self._auxiliares(token), *self._copula(token))
        hipotetico = any(
            verbo.morph.get("Mood") in (["Cnd"], ["Sub"], ["Imp"])
            or verbo.morph.get("Tense") == ["Fut"]
            or verbo.lemma_ in perfil.MODAIS
            or (verbo != token and verbo.lemma_ == "ir")
            for verbo in cadeia
        )
        sujeito = self._sujeito(token)
        sujeito_negativo = sujeito is not None and any(
            parte.lower_ in perfil.QUANTIFICADORES_NEGATIVOS
            for parte in (sujeito, *filhos(sujeito, "det"))
        )
        return bool(self._qualificadores(token) or hipotetico or sujeito_negativo or self._condicoes(token))

    def _opaca(self, token: Token) -> bool:
        grupo = self._grupo(token)
        papeis_compartilhados = ("obj", "iobj")
        if token.lemma_ in perfil.DECLARATIVOS:
            papeis_compartilhados += ("ccomp",)
        return bool(grupo) and (
            any(conector(parte) not in {"e", "mas", "porém"} for parte in grupo)
            or self._qualificadores(token)
            or self._foco_restritivo(token)
            or (
                token.pos_ in {"VERB", "AUX"} and not filhos(token, *_FOCO)
                and any(
                    filhos(parte, *papeis_compartilhados) and not filhos(parte, *_SUJEITOS)
                    for parte in grupo
                )
            )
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
                if pai.lemma_ not in perfil.DECLARATIVOS or self._restringe_afirmacao(pai) or self._opaca(pai):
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
            if not sujeitos and atual.lemma_ in perfil.MODAIS:
                # O modelo pode marcar um nome pré-modal como cc do infinitivo.
                nomes = [
                    candidato for subordinada in filhos(atual, "xcomp") for candidato in filhos(subordinada, "cc")
                    if candidato.pos_ == "PROPN" and candidato.i < atual.i and candidato == self.sentenca[0]
                ]
                if len(nomes) == 1:
                    return nomes[0]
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

    @staticmethod
    def _tracos(mencao: Token) -> tuple[tuple[str, ...], tuple[str, ...]]:
        # O gênero de um nome próprio nu pode ser um palpite do modelo.
        # A concordância de determinantes e adjetivos dá evidência independente.
        genero = mencao.morph.get("Gender")
        if mencao.pos_ == "PROPN":
            generos = {
                valor for parte in filhos(mencao, "amod", "det") for valor in parte.morph.get("Gender")
            }
            genero = list(generos) if len(generos) == 1 else []
        return tuple(genero), tuple(mencao.morph.get("Number"))

    def _referente(self, token: Token) -> Token:
        if token.lower_ not in {"ele", "ela", "eles", "elas"}:
            return token
        tracos = self._tracos(token)
        candidatos = {}
        for mencao in (*self.anteriores, *self.mencoes):
            if mencao.i >= token.i or mencao.head == token.head or len(coordenados(mencao)) > 1:
                continue
            if any(valor and esperado and valor != esperado for valor, esperado in zip(self._tracos(mencao), tracos)):
                continue
            candidatos[sem_preposicao(mencao).casefold()] = mencao
        if len(candidatos) == 1:
            candidato = next(iter(candidatos.values()))
            if all(tracos) and self._tracos(candidato) == tracos:
                return candidato
        return token

    def _frase(self, token: Token) -> str:
        return renderizar(subarvore(token))

    def _sujeitos(self, sujeito: Token) -> tuple[str, ...]:
        referente = self._referente(sujeito)
        return (self._frase(sujeito) if referente == sujeito else sem_preposicao(referente),)

    def _os_argumentos(
        self, token: Token, *, excluir: frozenset[int] = frozenset(), distribuir: bool = True,
    ) -> tuple[Argumento, ...]:
        argumentos = []
        condicoes = frozenset(parte.i for parte in self._condicoes(token))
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
                partes = subarvore(filho, cortar=condicoes)
                extras = self._grupo(filho)
                if extras:
                    partes += tuple(parte for extra in extras for parte in subarvore(extra, cortar=condicoes))
                alternativas = (renderizar(partes),)
                if papel == "ccomp" and token.lemma_ in perfil.DECLARATIVOS and not self._indireta(filho):
                    declarada = filho.idx
            else:
                grupo = coordenados(filho)
                if (
                    distribuir and papel == "obj" and token.lemma_ in perfil.OBJETO_DISTRIBUTIVO
                    and len(grupo) > 1 and all(conector(parte) == "e" for parte in grupo[1:])
                    and not self._qualificadores(token)
                    and not self._foco_restritivo(token)
                    and not any(parte.lower_ in perfil.FOCO_RESTRITIVO for parte in subarvore(filho))
                ):
                    alternativas = tuple(
                        renderizar(subarvore(parte, cortar=frozenset(t.i for t in filhos(parte, "cc", "conj"))))
                        for parte in grupo
                    )
                else:
                    alternativas = (self._frase(filho),)
            argumentos.append(Argumento(papel, filho.idx, alternativas, declarada))
        return tuple(sorted(argumentos, key=lambda arg: (_FOCO.index(arg.papel), arg.inicio)))

    def _adjuntos(self, token: Token, argumentos: tuple[Argumento, ...]) -> tuple[Token, ...]:
        argumentos_usados = {arg.inicio for arg in argumentos}
        candidatos = {*filhos(token, "advmod", "advcl", "obl"), *self._condicoes(token)}
        operadores = {*self._qualificadores(token), *self._foco_restritivo(token)}
        return tuple(
            filho for filho in sorted(candidatos - operadores, key=lambda parte: parte.i)
            if filho.idx not in argumentos_usados
        )

    def _contexto(self, token: Token, argumentos: tuple[Argumento, ...]) -> tuple[str, ...]:
        return tuple(
            renderizar(subarvore(filho), minuscula_inicial=True) for filho in self._adjuntos(token, argumentos)
        )

    def _origem(self, token: Token, regra: str) -> Origem:
        escopo, governador, complemento = self._escopo(token)
        return Origem(
            token.idx, token.idx + len(token), regra, escopo,
            governador.idx if governador is not None else None,
            complemento.idx if complemento is not None else None,
        )

    def _auxiliares(self, token: Token) -> tuple[Token, ...]:
        atual = token
        while True:
            auxiliares = filhos(atual, "aux")
            if auxiliares or dep(atual) != "conj" or filhos(atual, *_SUJEITOS):
                return auxiliares
            pai = self._pai_coordenado(atual)
            forma = atual.morph.get("VerbForm")
            if forma not in (["Inf"], ["Part"], ["Ger"]) or forma != pai.morph.get("VerbForm"):
                return ()
            atual = pai

    def _palavras_relacao(self, token: Token, copula: tuple[Token, ...] = ()) -> tuple[Token, ...]:
        particulas = tuple(
            filho for filho in filhos(token, "expl", "mark")
            if dep(filho) == "expl" or filho.pos_ == "PART"
        )
        return (
            *self._auxiliares(token), *particulas, *self._qualificadores(token), *self._foco_restritivo(token),
            *(copula or (token,)),
        )

    def _quadro_coordenado(self, token: Token, sujeito: Token) -> Quadro:
        restantes = [token]
        membros = []
        while restantes:
            membro = restantes.pop()
            membros.append(membro)
            restantes.extend(self._grupo(membro))
        membros.sort(key=lambda membro: membro.i)

        palavras = []
        argumentos = []
        sujeitos = dict.fromkeys(self._sujeitos(sujeito))
        origem = self._origem(token, "coordenação")
        conectores_reconhecidos = True
        for membro in membros:
            participante = self._sujeito(membro)
            if participante is not None:
                sujeitos.update(dict.fromkeys(self._sujeitos(participante)))
            copula = self._copula(membro)
            palavras.extend(self._palavras_relacao(membro, copula))
            marcadores = filhos(membro, "cc")
            if not marcadores and membro != token:
                marcadores = tuple(
                    parte for parte in filhos(membro, "punct") if parte.i < membro.i and parte.text in {",", ";"}
                )
                conectores_reconhecidos &= bool(marcadores)
            for marcador in marcadores:
                palavras.extend(subarvore(marcador))
            if copula:
                # O predicativo desempenha o papel de complemento da cópula.
                complementos = self._quadro_copular(membro, participante or sujeito, copula)[0].argumentos
            else:
                complementos = self._os_argumentos(membro, distribuir=False)
                for adjunto in self._adjuntos(membro, complementos):
                    palavras.extend(subarvore(adjunto))
            ligacao = conector(membro)
            if argumentos and complementos and ligacao:
                primeiro, *resto = complementos
                primeiro = replace(primeiro, alternativas=tuple(f"{ligacao} {texto}" for texto in primeiro.alternativas))
                complementos = (primeiro, *resto)
            argumentos.extend(complementos)

        if len(sujeitos) > 1 or not conectores_reconhecidos:
            # A projeção perderia a associação entre sujeitos, predicados e conectores.
            origem = replace(origem, escopo="coordenação")
        return Quadro(tuple(sujeitos), renderizar(palavras), tuple(argumentos), (), origem)

    def _quadro_verbal(self, token: Token, sujeito: Token) -> list[Quadro]:
        sujeitos = self._sujeitos(sujeito)
        partes_relacao = self._palavras_relacao(token)
        relacao = renderizar(partes_relacao)
        if self._opaca(token):
            return [self._quadro_coordenado(token, sujeito)]
        argumentos = self._os_argumentos(token)
        contexto = self._contexto(token, argumentos)
        subordinadas = filhos(token, "xcomp")
        if (
            token.lemma_ in perfil.MODAIS and len(subordinadas) == 1
            and argumentos and argumentos[0].papel == "xcomp"
        ):
            return [self._quadro_modal(token, subordinadas[0], sujeito, partes_relacao, contexto, argumentos[1:])]
        passivos = filhos(token, "aux:pass")
        if passivos or sujeito.dep_ == "nsubj:pass":
            quadros = [Quadro(sujeitos, relacao, argumentos, contexto, self._origem(token, "passiva"))]
            alternativa = self._voz_ativa(token, sujeito, passivos, self._qualificadores(token))
            if alternativa is not None:
                quadros.append(alternativa)
            return quadros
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

    def _quadro_modal(
        self, token: Token, subordinada: Token, sujeito: Token, palavras: tuple[Token, ...],
        contexto: tuple[str, ...], outros: tuple[Argumento, ...],
    ) -> Quadro:
        copula = self._copula(subordinada)
        palavras_subordinada = self._palavras_relacao(subordinada, copula)
        simples = (
            not filhos(subordinada, *_SUJEITOS, "mark")
            and not self._grupo(subordinada)
            and subordinada.lemma_ not in perfil.MODAIS
            and not any(filhos(filho, "cc") for filho in filhos(subordinada, "xcomp"))
        )
        if simples:
            complemento = (
                self._quadro_copular(subordinada, sujeito, copula) if copula
                else self._quadro_verbal(subordinada, sujeito)
            )[0]
            relacao = renderizar((*palavras, *palavras_subordinada))
            argumentos = complemento.argumentos
            contexto += complemento.contexto
        else:
            antepostos = tuple(termo for termo in palavras_subordinada if termo.i < token.i)
            relacao = renderizar((*palavras, *antepostos))
            cortes = frozenset(termo.i for termo in (sujeito, *antepostos))
            texto = renderizar(subarvore(subordinada, cortar=cortes))
            argumentos = (Argumento("xcomp", subordinada.idx, (texto,)),)
        return Quadro(self._sujeitos(sujeito), relacao, (*argumentos, *outros), contexto, self._origem(token, "modal"))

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
        if any(parte.lower_ in perfil.FOCO_RESTRITIVO for parte in subarvore(token)):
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
        palavras_relacao = self._palavras_relacao(token, copula)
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
            token.pos_ != "ADJ" or self._restringe_afirmacao(token) or self._opaca(token)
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
                    self._restringe_afirmacao(predicado) or self._opaca(predicado)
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
        if self._opaca(token) or self._restringe_afirmacao(token) or not any(
            parte.morph.get("Tense") in (["Past"], ["Imp"])
            for parte in (token, *self._auxiliares(token), *self._copula(token))
        ):
            return []
        quadros = []
        for evento in filhos(token, "obl"):
            lema = evento.lemma_.lower()
            if lema not in perfil.EVENTOS_COM_PARTICIPANTE and lema not in perfil.EVENTOS_COM_CONTROLE:
                continue
            if any(
                parte.lemma_.lower() in perfil.EVENTOS_NAO_REALIZADOS or parte.lower_ in perfil.NEGACAO
                for parte in filhos(evento, "amod", "acl", "advmod")
            ):
                continue
            marcadores = {"a", "em", "para"}
            complementos = filhos(evento, "nmod")
            destinos = [filho for filho in complementos if preposicao(filho) in marcadores]
            participantes = [filho for filho in complementos if preposicao(filho) == "de"]
            if len(destinos) != 1 or filhos(evento, "conj"):
                continue
            figura = destinos[0]
            if (
                lema in perfil.EVENTOS_COM_PARTICIPANTE and len(participantes) == 1
                and preposicao(evento) in {"durante", "após"}
            ):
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
