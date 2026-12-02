import json
import os
import subprocess
import sys
import unicodedata
import unittest
from pathlib import Path

from extrator import Extrator, Tripla, normalizar, projetar


DIRETORIO = Path(__file__).parent
EXEMPLO = (DIRETORIO / "exemplo.txt").read_text(encoding="utf-8").strip()


class ExtracaoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extrator = Extrator()

    def assert_triplas(self, texto, *triplas):
        self.assertEqual(self.extrator.extrair(texto), tuple(Tripla(*t) for t in triplas))

    def test_svo_com_nomes_ineditos(self):
        self.assert_triplas(
            "A astrônoma Zuleica mapeou o asteroide Turuá.",
            ("A astrônoma Zuleica", "mapeou", "o asteroide Turuá"),
        )
        self.assert_triplas(
            "A bióloga Nara revisou o relatório.",
            ("A bióloga Nara", "revisou", "o relatório"),
        )

    def test_preserva_complementos_secundarios(self):
        self.assert_triplas(
            "João convidou a pesquisadora Maíra para o Café Pinhão.",
            ("João", "convidou", "a pesquisadora Maíra para o Café Pinhão"),
        )

    def test_negacao_e_modalidade(self):
        self.assert_triplas("Nara não revisou o relatório.", ("Nara", "não revisou", "o relatório"))
        self.assert_triplas(
            "Ana pode não ter enviado o dossiê ao juiz ontem.",
            ("Ana", "pode não ter enviado ontem", "o dossiê ao juiz"),
        )

    def test_ordem_dos_operadores_modais(self):
        for operadores in ("não pode", "pode não"):
            with self.subTest(operadores=operadores):
                self.assert_triplas(
                    f"Lia {operadores} ajudar o diretor com voz clara.",
                    ("Lia", f"{operadores} ajudar", "o diretor com voz clara"),
                )
        self.assert_triplas(
            "O pesquisador não poderia fechar o laboratório.",
            ("O pesquisador", "não poderia fechar", "o laboratório"),
        )

    def test_copula_com_modificador_e_coordenacao(self):
        self.assert_triplas("Zuleica é muito calma.", ("Zuleica", "é", "muito calma"))
        self.assert_triplas(
            "Ana é calma e atenta.",
            ("Ana", "é", "calma"),
            ("Ana", "é", "atenta"),
        )
        self.assert_triplas(
            "O observador comprou um gato e vendeu uma moto.",
            ("O observador", "comprou", "um gato"),
            ("O observador", "vendeu", "uma moto"),
        )

    def test_objetos_diferenciam_adicao_e_disjuncao(self):
        self.assert_triplas(
            "Nara fotografou a ponte e a torre.",
            ("Nara", "fotografou", "a ponte"),
            ("Nara", "fotografou", "a torre"),
        )
        self.assert_triplas(
            "Nara fotografou a ponte ou a torre.",
            ("Nara", "fotografou", "a ponte ou a torre"),
        )
        self.assert_triplas(
            "Lia leu o relatório ou corrigiu a carta.",
            ("Lia", "leu ou corrigiu", "o relatório ou a carta"),
        )
        self.assert_triplas(
            "Lia leu ou corrigiu o relatório.",
            ("Lia", "leu ou corrigiu", "o relatório"),
        )

    def test_preserva_sujeito_coletivo(self):
        self.assert_triplas(
            "Lia e Zeca se reuniram na praça.",
            ("Lia e Zeca", "se reuniram", "na praça"),
        )

    def test_coordenacao_com_complemento_compartilhado_ou_foco(self):
        self.assert_triplas(
            "A professora vai ler e revisar o relatório.",
            ("A professora", "vai ler e revisar", "o relatório"),
        )
        self.assert_triplas(
            "A professora não vai ler e revisar o relatório.",
            ("A professora", "não vai ler e revisar", "o relatório"),
        )
        self.assert_triplas(
            "A professora pode ler ou revisar o relatório.",
            ("A professora", "pode", "ler ou revisar o relatório"),
        )
        self.assert_triplas(
            "A professora vai revisar o relatório e corrigir a carta.",
            ("A professora", "vai revisar", "o relatório"),
            ("A professora", "vai corrigir", "a carta"),
        )
        self.assert_triplas(
            "Nara fotografou apenas a ponte e a torre.",
            ("Nara", "fotografou", "apenas a ponte e a torre"),
        )
        self.assert_triplas(
            "A professora só vai revisar o relatório e corrigir a carta.",
            ("A professora", "só vai revisar e corrigir", "o relatório e a carta"),
        )

    def test_coordenacao_com_objeto_compartilhado_em_relato(self):
        conteudo = "os fiscais inspecionaram e fotografaram o prédio"
        self.assert_triplas(
            conteudo[:1].upper() + conteudo[1:] + ".",
            ("Os fiscais", "inspecionaram e fotografaram", "o prédio"),
        )
        texto = f"Lia disse que {conteudo}."
        self.assert_triplas(
            texto,
            ("Lia", "disse", f"que {conteudo}"),
            ("os fiscais", "inspecionaram e fotografaram", "o prédio"),
        )
        atribuicao, *quadros = self.extrator.quadros(texto)
        relato = next(quadro for quadro in quadros if quadro.origem.escopo == "relato")
        self.assertEqual(relato.origem.governador, atribuicao.origem.predicado)
        self.assertEqual(relato.origem.complemento, atribuicao.argumentos[0].oracao_declarada)
        self.assert_triplas(
            "Os fiscais inspecionaram o prédio e fotografaram a garagem.",
            ("Os fiscais", "inspecionaram", "o prédio"),
            ("Os fiscais", "fotografaram", "a garagem"),
        )
        self.assert_triplas(
            "Os fiscais examinaram, inspecionaram e fotografaram o prédio.",
            ("Os fiscais", "examinaram, inspecionaram e fotografaram", "o prédio"),
        )

    def test_disjuncao_com_sujeitos_distintos_fica_nos_quadros(self):
        texto = "Ana abriu a janela, ou Paulo fechou a porta."
        self.assert_triplas(texto)
        grupo, *_ = self.extrator.quadros(texto)
        self.assertEqual(grupo.sujeitos, ("Ana", "Paulo"))
        self.assertEqual(grupo.relacao, "abriu ou fechou")
        self.assertEqual(grupo.origem.escopo, "coordenação")

    def test_passiva_e_flexao_da_alternativa_ativa(self):
        self.assert_triplas(
            "O relatório foi revisado pela bióloga Nara.",
            ("O relatório", "foi revisado", "pela bióloga Nara"),
            ("a bióloga Nara", "revisou", "o relatório"),
        )
        self.assert_triplas(
            "Os relatórios foram lidos pelas pesquisadoras.",
            ("Os relatórios", "foram lidos", "pelas pesquisadoras"),
            ("as pesquisadoras", "leram", "os relatórios"),
        )

    def test_passiva_sem_agente(self):
        self.assert_triplas("A porta foi fechada.")
        quadro, = self.extrator.quadros("A porta foi fechada.")
        self.assertEqual((quadro.sujeitos, quadro.relacao), (("A porta",), "foi fechada"))
        self.assert_triplas(
            "O prédio foi fechado por três dias.",
            ("O prédio", "foi fechado", "por três dias"),
        )

    def test_passiva_modal_com_ordens_distintas_de_negacao(self):
        for operadores in ("não pode", "pode não", "pode"):
            with self.subTest(operadores=operadores):
                self.assert_triplas(
                    f"A carta {operadores} ser lida pela professora.",
                    ("A carta", f"{operadores} ser lida", "pela professora"),
                )
        self.assert_triplas(
            "O relatório não pode ser revisado pela professora.",
            ("O relatório", "não pode ser revisado", "pela professora"),
        )
        self.assert_triplas(
            "A porta não pode ter sido aberta pelo zelador.",
            ("A porta", "não pode ter sido aberta", "pelo zelador"),
        )
        self.assert_triplas(
            "A engenheira não pode ler a carta.",
            ("A engenheira", "não pode ler", "a carta"),
        )

    def test_foco_da_passiva_bloqueia_alternativa_ativa(self):
        self.assert_triplas(
            "A carta só foi lida pela professora.",
            ("A carta", "só foi lida", "pela professora"),
        )
        self.assert_triplas(
            "O relatório foi revisado apenas pela professora.",
            ("O relatório", "foi revisado", "apenas pela professora"),
        )
        self.assert_triplas(
            "A carta foi lida pela professora.",
            ("A carta", "foi lida", "pela professora"),
            ("a professora", "leu", "a carta"),
        )

    def test_controle_de_sujeito_sem_afirmar_xcomp(self):
        texto = "Lia tentou revisar o relatório."
        self.assert_triplas(texto, ("Lia", "tentou", "revisar o relatório"))
        quadros = self.extrator.quadros(texto)
        controlado = next(quadro for quadro in quadros if quadro.origem.escopo == "controle")
        self.assertEqual(controlado.sujeitos, ("Lia",))
        self.assertEqual(controlado.origem.governador, texto.index("tentou"))

    def test_atribuicao_preserva_escopo_e_vinculo(self):
        texto = "Nara disse que Ivo não revisou o relatório."
        self.assert_triplas(
            texto,
            ("Nara", "disse", "que Ivo não revisou o relatório"),
            ("Ivo", "não revisou", "o relatório"),
        )
        quadros = self.extrator.quadros(texto)
        conteudo = next(quadro for quadro in quadros if quadro.origem.escopo == "relato")
        self.assertEqual(conteudo.origem.predicado, texto.index("revisou"))
        self.assertEqual(conteudo.origem.governador, texto.index("disse"))
        self.assertEqual(quadros[0].argumentos[0].oracao_declarada, conteudo.origem.complemento)
        self.assertEqual(projetar(quadros), self.extrator.extrair(texto))
        self.assert_triplas(
            "Nara não disse que Ivo revisou o relatório.",
            ("Nara", "não disse", "que Ivo revisou o relatório"),
        )

    def test_relato_sob_negacao_nominal_e_hipotese(self):
        conteudo = "que Ivo revisou o relatório"
        for sujeito, relacao in (("Ninguém", "disse"), ("Ana", "teria dito"), ("Ana", "dirá")):
            with self.subTest(sujeito=sujeito, relacao=relacao):
                self.assert_triplas(f"{sujeito} {relacao} {conteudo}.", (sujeito, relacao, conteudo))
        self.assert_triplas(
            f"Ana disse {conteudo}.",
            ("Ana", "disse", conteudo),
            ("Ivo", "revisou", "o relatório"),
        )

    def test_condicao_modifica_relato_sem_virar_complemento(self):
        for verbo in ("disse", "anunciará"):
            with self.subTest(verbo=verbo):
                self.assert_triplas(
                    f"Se a verba chegar, Paulo {verbo} que Maria comprou a casa.",
                    ("Paulo", f"{verbo} se a verba chegar", "que Maria comprou a casa"),
                )
        self.assert_triplas(
            "A diretora disse, se a verba chegar, que a equipe comprou a casa.",
            ("A diretora", "disse se a verba chegar", "que a equipe comprou a casa"),
        )

    def test_interrogativa_indireta_e_direta(self):
        self.assert_triplas(
            "Nara perguntou se Ivo revisou o relatório.",
            ("Nara", "perguntou", "se Ivo revisou o relatório"),
        )
        self.assert_triplas(
            "Ana perguntou onde Ivo deixou as chaves.",
            ("Ana", "perguntou", "onde Ivo deixou as chaves"),
        )
        self.assert_triplas(
            "Lia perguntou se Ivo comprou pão e leite.",
            ("Lia", "perguntou", "se Ivo comprou pão e leite"),
        )
        self.assert_triplas(
            "Lia disse por que João comprou o carro.",
            ("Lia", "disse", "por que João comprou o carro"),
        )
        self.assert_triplas("Ivo revisou o relatório?")

    def test_contexto_na_oracao_correta_e_corref_ambigua(self):
        self.assert_triplas(
            "Rita encontrou Paula quando ela chegou.",
            ("Rita", "encontrou quando ela chegou", "Paula"),
        )
        self.assert_triplas(
            "Rita encontrou Paula. Ela fechou a janela.",
            ("Rita", "encontrou", "Paula"),
            ("Ela", "fechou", "a janela"),
        )
        self.assert_triplas(
            "Rita conversou com Clara. Ela fechou a porta.",
            ("Rita", "conversou", "com Clara"),
            ("Ela", "fechou", "a porta"),
        )
        self.assert_triplas(
            "A violinista ensaiou. Ela apresentou o concerto.",
            ("A violinista", "apresentou", "o concerto"),
        )

    def test_com_propriedade_e_companhia(self):
        self.assert_triplas(
            "Ana disse que o pesquisador é calmo, com voz suave.",
            ("Ana", "disse", "que o pesquisador é calmo"),
            ("Ana", "disse", "que o pesquisador tem voz suave"),
            ("o pesquisador", "é", "calmo"),
            ("o pesquisador", "tem", "voz suave"),
        )
        self.assert_triplas(
            "O músico estava feliz, com Joana.",
            ("O músico", "estava", "feliz, com Joana"),
        )
        self.assert_triplas(
            "O gerente saiu com um casaco amarelo.",
            ("O gerente", "saiu", "com um casaco amarelo"),
        )

    def test_evento_nominal_e_aposto_identificador(self):
        self.assert_triplas(
            "Durante a visita de Dora à escola, o diretor anunciou a reforma.",
            ("o diretor", "anunciou durante a visita de Dora à escola", "a reforma"),
            ("Dora", "visitou", "a escola"),
        )
        self.assert_triplas(
            "O nome da empresa: Árvore Azul.",
            ("O nome da empresa", "é", "Árvore Azul"),
        )
        self.assert_triplas(
            "Rita negou a identidade da empresa: Árvore Azul.",
            ("Rita", "negou", "a identidade da empresa: Árvore Azul"),
        )

    def test_eventos_nominais_exigem_contexto_de_realizacao(self):
        variantes = (
            ("Sem a visita de Dora à escola", "anunciou"),
            ("Durante a visita de Dora à escola", "anunciará"),
            ("Durante a visita de Dora à escola", "anunciaria"),
            ("Durante a eventual visita de Dora à escola", "anunciou"),
            ("Durante a visita planejada de Dora à escola", "anunciou"),
            ("Se ocorrer a visita de Dora à escola", "anunciou"),
        )
        for contexto, verbo in variantes:
            with self.subTest(contexto=contexto, verbo=verbo):
                self.assert_triplas(
                    f"{contexto}, o diretor {verbo} a reforma.",
                    ("o diretor", f"{verbo} {contexto[:1].lower()}{contexto[1:]}", "a reforma"),
                )

    def test_exemplo_original(self):
        triplas = self.extrator.extrair(EXEMPLO)
        self.assertIn(Tripla("O bebê real", "recebeu", "o nome de Archie Harrison"), triplas)
        self.assertIn(Tripla("a Duquesa de Sussex", "fez", "uma rápida aparição no Castelo de Windsor"), triplas)
        self.assertIn(Tripla("o bebê", "tem", "temperamento doce"), triplas)
        self.assertIn(Tripla("O príncipe", "disse", "que não sabe a quem ele puxou"), triplas)
        self.assertIn(Tripla("o nome do bebê real", "é", "Archie Harrison Mountbatten-Windsor"), triplas)
        self.assertFalse(any(tripla.relation in {"puxou", "não sabe"} for tripla in triplas))
        self.assertTrue(all(tripla.object for tripla in triplas))

    def test_normalizacao_e_deduplicacao(self):
        texto = "Maíra visitou São Luís.\nMaíra visitou São Luís."
        decomposto = unicodedata.normalize("NFD", texto.replace("\n", "\r\n"))
        esperado = '{"subject":"Maíra","relation":"visitou","object":"São Luís"}\n'
        self.assertEqual(self.extrator.jsonl(texto), esperado)
        self.assertEqual(self.extrator.jsonl(decomposto), esperado)
        self.assertEqual(normalizar("a\rb\r\nc\ud800"), "a\nb\nc\ufffd")
        for vazio in ("", " \r\n\t", "…"):
            self.assertEqual(self.extrator.jsonl(vazio), "")

    def test_bytes_na_mesma_instancia_e_em_processos_cli(self):
        texto = EXEMPLO + "\nLia fotografou a ponte e a torre.\nAna perguntou onde Ivo deixou as chaves."
        esperado = self.extrator.jsonl(texto).encode("utf-8")
        self.assertEqual(esperado, self.extrator.jsonl(texto).encode("utf-8"))
        self.assertEqual(esperado, Extrator().jsonl(texto).encode("utf-8"))
        for modo, seed in ((["--text", texto], "0"), ([], "731")):
            cli = subprocess.run(
                [sys.executable, "-m", "extrator", *modo], input=texto.encode("utf-8"),
                env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, check=True,
            )
            self.assertEqual(cli.stderr, b"")
            self.assertEqual(esperado, cli.stdout)
        cli = subprocess.run(
            [sys.executable, "-m", "extrator", "--file", str(DIRETORIO / "exemplo.txt")],
            capture_output=True, check=True,
        )
        self.assertEqual(cli.stdout, self.extrator.jsonl(EXEMPLO).encode("utf-8"))
        for linha in esperado.splitlines():
            self.assertEqual(list(json.loads(linha)), ["subject", "relation", "object"])

    def test_dependencia_ausente_tem_erro_claro(self):
        cli = subprocess.run(
            [sys.executable, "-S", "-m", "extrator", "--text", "Lia revisou o relatório."],
            capture_output=True,
        )
        self.assertEqual(cli.returncode, 1)
        self.assertEqual(cli.stdout, b"")
        self.assertIn(b"pip install -r requirements.txt", cli.stderr)


if __name__ == "__main__":
    unittest.main()
