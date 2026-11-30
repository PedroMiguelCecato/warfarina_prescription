"""Controles e saídas Jupyter do dashboard, sem regras de avaliação ou inferência."""

from dataclasses import dataclass, field
from itertools import count
import logging

from IPython.display import HTML, Markdown, clear_output, display
import ipywidgets as w
import pandas as pd

import avaliacao_final_utils as av
import dashboard_views as views
import simulacao_caso as sim


def seletor(rotulos, descricao, valor=None, *, classe=w.Dropdown):
    return classe(options=[(rotulo, chave) for chave, rotulo in rotulos.items()],
                  description=descricao, value=valor, style={"description_width": "initial"},
                  layout=w.Layout(width="auto", min_width="235px"))


def linha(*controles):
    return w.Box(controles, layout=w.Layout(display="flex", flex_flow="row wrap", gap="10px"))


def grafico(figura):
    figura.show(renderer="plotly_mimetype", config={"displaylogo": False, "responsive": True})


def tabela(dados, colunas=None):
    if dados.empty:
        print(views.SEM_REGISTROS)
        return
    quadro = dados.loc[:, colunas].copy() if colunas is not None else dados.copy()
    if "modelo" in quadro:
        quadro["modelo"] = quadro["modelo"].map(av.ROTULOS_MODELOS)
    if "dataset" in quadro:
        quadro["dataset"] = quadro["dataset"].map(views.BASES)
    quadro = quadro.rename(columns={
        **views.METRICAS, "n_consultas": "Consultas", "n_pacientes": "Pacientes",
        "dataset": "Base", "modelo": "Comparador", "mediana_residuo": "Mediana do resíduo (mg)",
        "predito": "Predição (mg)", "residuo": "Resíduo (mg)", "erro_abs": "Erro absoluto (mg)",
        "maior_erro_absoluto": "Maior erro absoluto (mg)", "record_id_maior_erro": "Consulta com maior erro",
        "estimativa_mg": "Estimativa (mg)", "ic_inf_mg": "IC95% inf. (mg)", "ic_sup_mg": "IC95% sup. (mg)",
    })
    html = quadro.to_html(index=False, float_format=lambda v: f"{v:.3f}", na_rep="Indisponível", border=0)
    display(HTML(f'<div style="overflow:auto;max-height:430px">{html}</div>'))


@dataclass
class Paineis:
    dashboard: views.Dashboard | None
    _desligar: dict = field(default_factory=dict, init=False)

    def exibir(self, chave, controles, render, *, observar=None, inicial=True):
        if chave in self._desligar:
            self._desligar.pop(chave)()
        saida, ocupado = w.Output(), False
        alvos = controles if observar is None else observar
        callbacks = [alvo for alvo in alvos if isinstance(alvo, (w.ValueWidget, w.Button))]

        def atualizar(_=None):
            nonlocal ocupado
            if ocupado or self.dashboard is None:
                return
            ocupado = True
            try:
                with saida:
                    clear_output(wait=True)
                    try:
                        render()
                    except (OSError, ValueError) as erro:
                        print(str(erro))
            except Exception:
                logging.getLogger("dashboard").exception("Falha ao atualizar %s", chave)
                with saida:
                    clear_output(wait=True)
                    print("Não foi possível atualizar esta visualização. Consulte o log do kernel.")
            finally:
                ocupado = False

        def desligar():
            for alvo in callbacks:
                if isinstance(alvo, w.Button):
                    alvo.on_click(atualizar, remove=True)
                else:
                    alvo.unobserve(atualizar, names="value")
            saida.close()

        self._desligar[chave] = desligar
        for alvo in callbacks:
            if isinstance(alvo, w.Button):
                alvo.on_click(atualizar)
            else:
                alvo.observe(atualizar, names="value")
        display(w.VBox([linha(*controles), saida]))
        if self.dashboard is None:
            with saida:
                print("Visualização indisponível. Confira a validação da publicação acima.")
        elif inicial:
            atualizar()


def seletor_paciente():
    return seletor({None: "Selecione um paciente"}, "Paciente")


def atualizar_pacientes(dashboard, base, escolha, opcional=True):
    antigo = escolha.value
    existentes = dashboard.por_paciente[base]
    rotulo = "Todos os pacientes" if opcional else "Selecione um paciente"
    opcoes = [(rotulo, None), *((p, p) for p in existentes)]
    if list(escolha.options) != opcoes:
        escolha.options = opcoes
        escolha.value = antigo if antigo in existentes else None


def mostrar_discordancia(previsoes):
    resumo = views.discordancia_modelos(previsoes)
    grafico(views.fig_discordancia_modelos(previsoes))
    if resumo:
        tabela(pd.Series(resumo).rename_axis("Discordância entre modelos").reset_index(name="Valor"))


def _campos_simulacao(features):
    campos = {}
    for nome in features:
        campos[nome] = w.Text(description=nome, disabled=nome in sim.CAMPOS_INR_DERIVADOS,
                             style={"description_width": "initial"}, layout=w.Layout(width="265px"))
    return campos


def _derivados_inr(campos):
    return sim.derivar_inr(*(campos[nome].value for nome in sim.CAMPOS_INR_ORIGEM))


def _campos_caso(features):
    campos = _campos_simulacao(features)

    def atualizar_inr(_):
        try:
            derivados = _derivados_inr(campos)
        except ValueError:
            derivados = {}
        for nome in sim.CAMPOS_INR_DERIVADOS:
            campos[nome].value = str(derivados.get(nome, ""))

    for nome in sim.CAMPOS_INR_ORIGEM:
        campos[nome].observe(atualizar_inr, names="value")
    return campos


def _valores_caso(campos):
    valores = {nome: campo.value for nome, campo in campos.items()}
    valores.update(_derivados_inr(campos))
    return valores


def _executar_caso(caso, dataset, cache):
    try:
        previsoes = sim.predizer_caso_ficticio(caso, dataset, cache)
    except (OSError, av.ErroAvaliacao) as erro:
        print(f"Modelos de {views.BASES[dataset]} indisponíveis. {erro}")
        return
    display(Markdown(f"**{sim.TITULO}**\n\n{sim.AVISO}"))
    tabela(previsoes.rename(columns={"predito": "Predição experimental (mg)"}))
    mostrar_discordancia(previsoes)


def _botao_simulacao():
    return w.Button(description="Executar simulação", button_style="primary", layout=w.Layout(width="175px"))


def formulario_clean(painel, cache):
    campos = _campos_caso(av.FEATURES_CLEAN)
    executar = _botao_simulacao()

    def mostrar():
        _executar_caso(_valores_caso(campos), av.CLEAN, cache)

    painel("simulação clean", [linha(*campos.values()), executar], mostrar, observar=[executar], inicial=False)


def formulario_historico(painel, cache):
    campos = _campos_caso(av.FEATURES_CLEAN)
    data_atual = w.DatePicker(description="Data atual")
    eventos = w.VBox()
    adicionar = w.Button(description="Adicionar consulta anterior", layout=w.Layout(width="230px"))
    sequencia = count(1)
    executar = _botao_simulacao()
    linhas = {}

    def adicionar_evento(_):
        ordem = next(sequencia)
        data = w.DatePicker(description=f"Data ({ordem})", layout=w.Layout(width="195px"))
        inr, dose = _campos_simulacao(("inr", "dose_atual")).values()
        remover = w.Button(description="Remover", layout=w.Layout(width="90px"))
        grupo = linha(data, inr, dose, remover)

        def remover_evento(_):
            linhas.pop(ordem)
            eventos.children = tuple(l for l in eventos.children if l is not grupo)
            for widget in (*grupo.children, grupo):
                widget.close()

        remover.on_click(remover_evento)
        linhas[ordem] = data, inr, dose
        eventos.children += (grupo,)

    def mostrar():
        historico = [{"ordem": ordem, "data": data.value, "inr": inr.value, "dose_atual": dose.value}
                      for ordem, (data, inr, dose) in linhas.items()]
        caso = sim.derivar_features_incremented(_valores_caso(campos), data_atual.value, historico)
        print(f"Histórico elegível · {caso.history_count} consultas · última em {caso.history_latest_date:%d/%m/%Y}")
        tabela(pd.Series(caso.features).rename_axis("Feature").reset_index(name="Valor"))
        _executar_caso(caso.features, av.INCREMENTED, cache)

    adicionar.on_click(adicionar_evento)
    interface = w.VBox([linha(*campos.values()), data_atual, adicionar, eventos, executar])
    painel("simulação por histórico", [interface], mostrar, observar=[executar], inicial=False)


def formulario_avancado(painel, cache):
    campos = _campos_caso(av.FEATURES[av.INCREMENTED])
    atestar = w.Checkbox(description="Atesto pelo menos quatro consultas anteriores elegíveis, com a ordem e as janelas da EDA.",
                        indent=False, layout=w.Layout(width="auto"))
    executar = _botao_simulacao()

    def mostrar():
        caso = sim.validar_incremented_avancado(_valores_caso(campos), historico_atestado=atestar.value)
        print(sim.AVISO_AVANCADO)
        _executar_caso(caso, av.INCREMENTED, cache)

    interface = w.VBox([linha(*campos.values()), atestar, executar])
    painel("simulação manual", [interface], mostrar, observar=[executar], inicial=False)
