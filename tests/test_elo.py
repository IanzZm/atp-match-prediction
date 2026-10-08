import math

from src.elo import atualizar_elo, elo_inicial, prob_vitoria


def test_elos_iguais_dao_50_por_cento():
    assert prob_vitoria(1500, 1500) == 0.5


def test_favorito_tem_mais_de_50_por_cento():
    assert prob_vitoria(1800, 1500) > 0.5


def test_ganho_do_elo_nunca_passa_de_k():
    # zebra extrema: Elo 800 vence Elo 2000 -> ganho limitado a K (32)
    novo_vencedor, novo_perdedor = atualizar_elo(800, 2000, 32, 32)
    assert 0 < novo_vencedor - 800 <= 32
    assert 0 < 2000 - novo_perdedor <= 32


def test_soma_dos_elos_se_conserva_com_k_igual():
    novo_vencedor, novo_perdedor = atualizar_elo(1600, 1400, 32, 32)
    assert math.isclose(novo_vencedor + novo_perdedor, 3000)


def test_estreante_com_pontos_de_referencia_nasce_com_1500():
    assert math.isclose(elo_inicial(131, 131), 1500)
