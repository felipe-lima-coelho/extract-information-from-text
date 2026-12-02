# Extração determinística de triplas

Extrator local de texto em português. Cada linha da saída JSONL em UTF-8 contém uma tripla com `subject`, `relation` e `object`. O código usa análise sintática em CPU, com spaCy 3.7.5, modelo `pt_core_news_sm` 3.7.0, semente 0 e perfil linguístico `pt-BR-1`. A rede é necessária para a instalação inicial das dependências. [Release do modelo](https://github.com/explosion/spacy-models/releases/tag/pt_core_news_sm-3.7.0)

## Instalação e uso

Na raiz do repositório, use Python 3.12 de 64 bits. Estes comandos foram verificados no Windows com PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m extrator --text "Nara fotografou a ponte e a torre."
.\.venv\Scripts\python -m extrator --file tests/exemplo.txt
```

Em Linux ou macOS, os caminhos equivalentes são `python3.12` para criar a venv e `.venv/bin/python` para executá-la. Sem opções, a CLI lê a entrada padrão em UTF-8. Os diagnósticos são escritos em stderr e a saída JSONL é escrita em stdout. Uma instalação ausente ou incompatível gera erro com o comando para instalar as versões fixadas.

```jsonl
{"subject":"Nara","relation":"fotografou","object":"a ponte"}
{"subject":"Nara","relation":"fotografou","object":"a torre"}
```

A API Python oferece as triplas em registros imutáveis, o JSONL e os quadros com informações de escopo e origem.

```python
from extrator import Extrator

extrator = Extrator()
texto = "Nara disse que Ivo não revisou o relatório."
triplas = extrator.extrair(texto)
quadros = extrator.quadros(texto)
jsonl = extrator.jsonl(texto)
```

## Regras e fronteiras

- A análise recebe texto com finais de linha LF e Unicode NFC. Substitutos Unicode isolados são trocados por U+FFFD. A renderização preserva a caixa dos constituintes, remove a pontuação nas bordas e reduz lacunas entre tokens a um espaço. A inicial de um adjunto ou paciente deslocado para dentro da tripla pode passar para minúscula.
- Os quadros mantêm sujeito, relação, argumentos em ordem de foco, contexto e posição do predicado no texto normalizado. O foco segue `ccomp > xcomp > obj > iobj > obl`. Auxiliares, modalizadores e negação ficam com o predicado. A projeção mantém preposições no sintagma a que pertencem, coloca adjuntos identificados na relação e inclui os argumentos secundários no objeto. Cópulas ficam na relação e predicativos com seus modificadores ficam no objeto.
- Sujeitos explícitos vêm de `nsubj` ou `csubj`. Predicados coordenados podem herdar sujeito e auxiliar. Complementos abertos podem usar o sujeito ou objeto de um verbo de controle licenciado. A ação controlada fica sob o verbo que a governa. O extrator separa predicados aditivos com argumentos próprios e distribui objetos com `e` para verbos licenciados pelo perfil. Quando mantém um grupo verbal unido, os verbos e conectores compõem a relação, e os complementos aparecem no objeto na ordem dos respectivos predicados. Grupos de alternativas com sujeitos distintos permanecem nos quadros.
- Uma fala declarativa pode gerar tanto a tripla de atribuição quanto a tripla do conteúdo. `quadros()` preserva o vínculo por meio de `origem.governador` e `origem.complemento`. Use esses quadros para distinguir conteúdo relatado de uma afirmação da oração principal. Perguntas indiretas ficam inteiras no complemento, e perguntas diretas ficam fora da projeção. Complementos de relatos negados, futuros ou condicionais ficam dentro da atribuição.
- A voz passiva é preservada, inclusive com modais e negação em ordem textual. A forma ativa adicional exige agente expresso e uma flexão admitida pelo perfil. A presença de um operador de foco como `só` ou `apenas` mantém apenas a passiva. Candidatos a agente sem a marca sintática do modelo exigem um núcleo ocupacional e `por` contraído com artigo definido.
- A correferência procura um único antecedente nominal que concorde em gênero e número para `ele`, `ela`, `eles` ou `elas`, na mesma frase ou na anterior. Candidatos com traços desconhecidos ainda podem bloquear uma resolução ambígua. Em nomes próprios, a indicação de gênero precisa de concordância textual, como a de um determinante. Predicados com sujeito omitido fora das regras de coordenação e controle podem ficar sem quadro.
- Eventos nominais exigem uma entrada no léxico, evidência de participante e contexto afirmativo passado que indique realização. Menções hipotéticas, futuras ou negadas são preservadas como contexto. A leitura de `com` como `ter` exige uma construção copular e um atributo modificado licenciado, como `com voz suave`. A identificação nominal exige um aposto de nome próprio associado a um rótulo como `nome` ou `título`.
- A projeção exige três campos preenchidos. Um intransitivo sem complemento pode ficar representado apenas nos quadros. A ordem das linhas segue a posição do predicado e a ordem das alternativas nas regras. Duplicatas exatas são removidas mantendo a primeira ocorrência.

O processamento depende da análise do modelo para português. Orações complexas, elipses, erros de análise, significados dependentes do contexto e textos de outros idiomas podem gerar lacunas ou interpretações incorretas. Perguntas indiretas com destinatário expresso e coordenações com vários participantes dependem de o modelo vincular os constituintes aos predicados correspondentes. O documento é carregado e analisado por inteiro. Entradas muito extensas, inclusive sequências longas sem separadores, podem consumir bastante tempo e memória. A repetibilidade vale com ambiente e perfil fixados. Mudanças de versões, do perfil ou da plataforma podem afetar o resultado.

## Verificação

```powershell
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Os testes verificam frases independentes e casos adversariais, incluindo negação, modalidade, voz passiva com e sem agente, fala e perguntas, coordenação, nomes inéditos, ambiguidade, Unicode e entrada vazia. A sequência de bytes é comparada em execuções repetidas da API e em processos separados da CLI com `PYTHONHASHSEED` 0 e 731. O teste também compara as três formas de entrada da CLI.

### Comparação com a referência

[Texto do exemplo](tests/exemplo.txt) e [referência original](tests/referencia.jsonl). O extrator produz 9 triplas. A comparação literal das três colunas tem 0 coincidências, 11 triplas da referência faltantes e 9 triplas produzidas diferentes da referência. Por exemplo, `recebeu o nome de | Archie Harrison` na referência vira `recebeu | o nome de Archie Harrison` na convenção sintática adotada. A partir de `o bebê é muito calmo`, o extrator mantém `o bebê` como sujeito, enquanto a referência usa `O bebê real`.

Pelo conteúdo, 8 das 11 triplas de referência têm correspondência e uma tem correspondência parcial. A atribuição ao príncipe preserva `que não sabe a quem ele puxou`, com o pronome da fonte. As duas proposições restantes pedem a inferência de que o príncipe brincou *ao* falar e a atribuição de um sujeito ao trecho `não sabe`. A coordenação e a elipse do trecho deixam essas ligações fora da projeção.
