"""Operações de árvore que preservam a ordem e as fronteiras do texto."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.tokens import Token


def dep(token: Token) -> str:
    return token.dep_.partition(":")[0]


def filhos(token: Token, *rotulos: str) -> tuple[Token, ...]:
    return tuple(filho for filho in token.children if (
        not rotulos or dep(filho) in rotulos or filho.dep_ in rotulos
    ))


def subarvore(
    raiz: Token, *, cortar_dep: frozenset[str] = frozenset(), cortar: frozenset[int] = frozenset(),
) -> tuple[Token, ...]:
    restantes = [raiz]
    tokens = []
    while restantes:
        token = restantes.pop()
        if token.i in cortar:
            continue
        tokens.append(token)
        restantes.extend(filho for filho in token.children if dep(filho) not in cortar_dep)
    return tuple(sorted(tokens, key=lambda token: token.i))


def coordenados(raiz: Token) -> tuple[Token, ...]:
    restantes = [raiz]
    grupo = []
    while restantes:
        token = restantes.pop()
        grupo.append(token)
        restantes.extend(filhos(token, "conj"))
    return tuple(sorted(grupo, key=lambda token: token.i))


def conector(token: Token) -> str:
    return " ".join(parte.lower_ for filho in filhos(token, "cc") for parte in subarvore(filho))


def preposicao(token: Token) -> str:
    return next((filho.lemma_.lower().split()[0] for filho in filhos(token, "case") if filho.lemma_), "")


_ARTIGOS_CONTRAIDOS = {
    "à": "a", "às": "as", "ao": "o", "aos": "os",
    "da": "a", "das": "as", "do": "o", "dos": "os",
    "na": "a", "nas": "as", "no": "o", "nos": "os",
    "pela": "a", "pelas": "as", "pelo": "o", "pelos": "os",
}


def sem_preposicao(token: Token, *, preservar_artigo: bool = True) -> str:
    casos = filhos(token, "case")
    artigo = _ARTIGOS_CONTRAIDOS.get(casos[0].lower_, "") if casos and preservar_artigo else ""
    partes = subarvore(token, cortar=frozenset(caso.i for caso in casos))
    return " ".join(parte for parte in (artigo, renderizar(partes)) if parte)


def renderizar(tokens: Iterable[Token], *, minuscula_inicial: bool = False) -> str:
    ordenados = sorted({token.i: token for token in tokens if not token.is_space}.values(), key=lambda t: t.i)
    esquerda = 0
    direita = len(ordenados)
    while esquerda < direita and ordenados[esquerda].is_punct:
        esquerda += 1
    while direita > esquerda and ordenados[direita - 1].is_punct:
        direita -= 1
    partes = []
    anterior = None
    for token in ordenados[esquerda:direita]:
        palavra = token.text
        if anterior is None and minuscula_inicial and token.is_sent_start and token.pos_ != "PROPN":
            palavra = palavra[:1].lower() + palavra[1:]
        if anterior is not None and token.idx != anterior.idx + len(anterior):
            partes.append(" ")
        partes.append(palavra)
        anterior = token
    return "".join(partes)
