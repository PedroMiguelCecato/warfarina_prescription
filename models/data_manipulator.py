import pandas as pd
import matplotlib.pyplot as plt

class DataManipulation:
    def __init__(self, data=None):
        self.data_original = data
        self.data_original_final = None
        self.data_weekly = None
        self.data_weekly_final = None

        if self.data_original is not None:
            self._fit_data()
        else:
            print("Dados não definidos. Use set_data() para definir os dados.")

    # =========================
    # Infraestrutura básica
    # =========================
    def check_data(self):        
        if self.data_original is None:
            raise ValueError("Dados não definidos. Use set_data() para definir os dados.")

        if self.data_original_final is None or self.data_weekly is None or self.data_weekly_final is None:
            self._fit_data()

    def set_data(self, data=None):
        self.data_original = data
        self.data_original_final = None
        self.data_weekly = None
        self.data_weekly_final = None

        self.check_data()

    def get_data_original(self):
        self.check_data()
        return self.data_original, self.data_original_final

    def get_data_weekly(self):
        self.check_data()
        return self.data_weekly, self.data_weekly_final
    
    # =========================
    # Leitura e execução
    # =========================
    def _fit_data(self):
        data = self.data_original.copy()

        data = data.rename(columns={
            'PACIENTE_ARQUIVO': 'paciente',
            'Test_Date':        'test_data',
            'INR':              'inr',
            'META_INR_INFERIOR':'inr_min',
            'META_INR_SUPERIOR':'inr_max',
            'DOSE_SEMANAL':     'dose_semanal',
            'DOSE_PRESCRITA':   'dose_prescrita',
            'FONTE':            'fonte_dados',
            'INR_ALVO_MEDIO':   'inr_medio_alvo',
            'ERRO_INR':         'inr_medio_erro',
            'BIN_ERRO_INR':     'inr_medio_erro_bin',
            'BIN_DOSE':         'dose_semanal_bin'
        })

        colunas_ord = [
            'paciente', 'test_data', 'dose_semanal', 'dose_prescrita',
            'inr', 'inr_min', 'inr_max', 'inr_medio_alvo', 'inr_medio_erro', 'fonte_dados'
        ]

        tipos_colunas = {
            'paciente':       'string',
            'test_data':      'datetime64[ns]',
            'dose_semanal':   'float',
            'dose_prescrita': 'float',
            'inr':            'float',
            'inr_min':        'float',
            'inr_max':        'float',
            'inr_medio_alvo': 'float',
            'inr_medio_erro': 'float',
            'fonte_dados':    'string'
        }

        data_ord = [c for c in colunas_ord if c in data.columns]
        data     = data[data_ord]

        for col in data_ord:
            if col == 'test_data':
                data[col] = pd.to_datetime(data[col], errors='coerce')
            else:
                data[col] = data[col].astype(tipos_colunas[col], errors='ignore')

        data = data.sort_values('test_data').reset_index(drop=True)

        # ── ADICIONADO: days_since_last_record calculado aqui, antes de qualquer split ──
        # Assim tanto data_original quanto data_original_final já possuem a coluna,
        # sem perda de nenhum registro por conta do corte de lags em _create_time_features
        data['days_since_last_record'] = (
            data['test_data'].diff().dt.days.fillna(0).astype(int)
        )

        # gerar e salvar datasets
        self.data_original       = data.copy()                            # ← já tem days_since_last_record
        self.data_original_final = self._create_time_features(data=data) # ← herda a coluna via df = data.copy()

        self.data_weekly         = self._create_weekly_features(data=data)        # ← weeks_since_last_real calculado dentro
        self.data_weekly_final   = self._create_time_features(data=self.data_weekly) # ← herda weeks_since_last_real

    # =========================
    # Manipulação de dados
    # =========================
    def _create_weekly_features(self, data, freq_days=7, tolerance_days=3):
        df   = data.copy()
        orig = df[[
            'paciente', 'test_data', 'dose_semanal', 'dose_prescrita',
            'inr', 'inr_min', 'inr_max', 'inr_medio_alvo', 'inr_medio_erro', 'fonte_dados'
        ]].copy()
        orig = orig.dropna(subset=['test_data']).reset_index(drop=True)

        start        = orig['test_data'].min()
        end          = orig['test_data'].max()
        weekly_dates = pd.date_range(start=start, end=end, freq=f'{int(freq_days)}D')
        rows         = []
        tol          = pd.Timedelta(days=int(tolerance_days))

        for d in weekly_dates:
            diffs      = (orig['test_data'] - d).abs()
            close_mask = diffs <= tol

            if close_mask.any():
                candidates             = orig[close_mask].copy()
                candidates['abs_diff'] = (candidates['test_data'] - d).abs()
                candidates             = candidates.sort_values(['abs_diff', 'test_data'], ascending=[True, False])
                chosen                 = candidates.iloc[0].to_dict()
                chosen['test_data']    = d
                chosen['generated']    = 0
                rows.append(chosen)
                continue

            prev_df  = orig[orig['test_data'] < d]
            next_df  = orig[orig['test_data'] > d]
            prev_row = prev_df.iloc[-1] if len(prev_df) > 0 else None
            next_row = next_df.iloc[0]  if len(next_df) > 0 else None

            if prev_row is None and next_row is None:
                continue

            if prev_row is None:
                ref           = next_row
                inr_val       = float(next_row['inr'])
                dose_val      = next_row['dose_semanal']
                dose_pres_val = next_row['dose_prescrita']
                inr_min_val   = next_row['inr_min']
                inr_max_val   = next_row['inr_max']
                alvo_val      = next_row['inr_medio_alvo']
                fonte_val     = next_row['fonte_dados']

            elif next_row is None:
                ref           = prev_row
                inr_val       = float(prev_row['inr'])
                dose_val      = prev_row['dose_semanal']
                dose_pres_val = prev_row['dose_prescrita']
                inr_min_val   = prev_row['inr_min']
                inr_max_val   = prev_row['inr_max']
                alvo_val      = prev_row['inr_medio_alvo']
                fonte_val     = prev_row['fonte_dados']

            else:
                prev_date   = pd.to_datetime(prev_row['test_data'])
                next_date   = pd.to_datetime(next_row['test_data'])
                total_delta = (next_date - prev_date).days
                fraction    = ((d - prev_date).days / total_delta if total_delta != 0 else 0.5)
                fraction    = max(0.0, min(1.0, fraction))
                inr_val     = float(prev_row['inr']) + (float(next_row['inr']) - float(prev_row['inr'])) * fraction
                ref           = prev_row
                dose_val      = prev_row['dose_semanal']
                dose_pres_val = prev_row['dose_prescrita']
                inr_min_val   = prev_row['inr_min']
                inr_max_val   = prev_row['inr_max']
                alvo_val      = prev_row['inr_medio_alvo']
                fonte_val     = prev_row['fonte_dados']

            erro_val = round(float(inr_val) - float(alvo_val), 3) if pd.notna(alvo_val) else None

            rows.append({
                'paciente'      : ref['paciente'],
                'test_data'     : d,
                'dose_semanal'  : dose_val,
                'dose_prescrita': dose_pres_val,
                'inr'           : round(float(inr_val), 3),
                'inr_min'       : inr_min_val,
                'inr_max'       : inr_max_val,
                'inr_medio_alvo': alvo_val,
                'inr_medio_erro': erro_val,
                'fonte_dados'   : fonte_val,
                'generated'     : 1,
            })

        weekly_df = pd.DataFrame(rows)
        weekly_df = weekly_df.sort_values('test_data').reset_index(drop=True)

        # ── inr_diff ──
        if not weekly_df.empty:
            weekly_df['inr_diff'] = weekly_df['inr'].diff().round(3)
            weekly_df.loc[0, 'inr_diff'] = 0.0
        else:
            weekly_df['inr_diff'] = pd.Series(dtype=float)

        weekly_df['inr_diff'] = weekly_df['inr_diff'].fillna(0.0).round(3)

        # ── weeks_since_last_real calculado aqui (pertence ao dado weekly bruto) ──
        last_real_date = None
        weeks_since    = []

        for _, row in weekly_df.iterrows():
            if row['generated'] == 0:
                last_real_date = row['test_data']
                weeks_since.append(0)
            else:
                weeks_since.append(
                    (row['test_data'] - last_real_date).days // 7
                    if last_real_date is not None else None
                )

        weekly_df['weeks_since_last_real'] = weeks_since  # ← já presente no data_weekly E herdado pelo data_weekly_final

        cols_order    = [
            'paciente', 'test_data', 'dose_semanal', 'dose_prescrita',
            'inr', 'inr_diff', 'inr_min', 'inr_max',
            'inr_medio_alvo', 'inr_medio_erro',
            'fonte_dados', 'generated', 'weeks_since_last_real' 
        ]
        existing_cols = [c for c in cols_order if c in weekly_df.columns]
        weekly_df     = weekly_df[existing_cols]

        return weekly_df

    def _create_time_features(self, data):
        df = data.copy()   

        df['month'] = df['test_data'].dt.month.astype(int)

        lags_inr                  = [1, 2, 3, 4]
        roll_windows_inr          = [2, 4]
        lags_dose_semanal         = [1, 2]
        roll_windows_dose_semanal = [2]

        for lag in lags_inr:
            df[f'inr_lag_{lag}'] = df['inr'].shift(lag)

        for lag in lags_dose_semanal:
            df[f'dose_semanal_lag_{lag}'] = df['dose_semanal'].shift(lag)

        for w in roll_windows_inr:
            df[f'inr_roll_window_{w}'] = df['inr'].shift(1).rolling(window=w, min_periods=1).mean()

        for w in roll_windows_dose_semanal:
            df[f'dose_semanal_roll_window_{w}'] = df['dose_semanal'].shift(1).rolling(window=w, min_periods=1).mean()

        min_lag  = max(lags_inr) if lags_inr else 0
        df_final = df.iloc[min_lag:].reset_index(drop=True)

        return df_final

    # =========================
    # Plot principal
    # =========================
    def plot_inr(self, low=2.0, high=3.0):
        self.check_data()

        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
        fig.suptitle(f"Série Temporal do INR — Paciente: {self.dataset_original_final['paciente'].iloc[0]}", 
                    fontsize=14, fontweight='bold')

        datasets = [
            (self.dataset_original_final, axes[0], "Dados Originais (sem interpolação)"),
            (self.dataset_weekly_final,   axes[1], "Dados Semanais (com interpolação)"),
        ]

        for df, ax, subtitle in datasets:
            # ── faixa alvo ───────────────────────────────────────────────────
            _low  = df['inr_min'].iloc[0] if 'inr_min' in df.columns and not df['inr_min'].isna().all() else low
            _high = df['inr_max'].iloc[0] if 'inr_max' in df.columns and not df['inr_max'].isna().all() else high

            # ── separar pontos reais vs gerados (só existe no weekly) ────────
            has_generated = 'generated' in df.columns

            if has_generated:
                real = df[df['generated'] == 0]
                gen  = df[df['generated'] == 1]
            else:
                real = df
                gen  = pd.DataFrame()

            # ── linha contínua sobre todos os pontos ─────────────────────────
            ax.plot(df['test_data'], df['inr'],
                    linestyle='-', color='steelblue', linewidth=1.5, zorder=1)

            # ── pontos reais ─────────────────────────────────────────────────
            ax.scatter(real['test_data'], real['inr'],
                    color='steelblue', s=40, zorder=3, label='Exame real')

            # ── pontos gerados (interpolados) ────────────────────────────────
            if not gen.empty:
                ax.scatter(gen['test_data'], gen['inr'],
                        color='orange', s=25, marker='x', zorder=2, label='Interpolado')

            # ── faixa alvo ───────────────────────────────────────────────────
            ax.axhspan(_low, _high, alpha=0.15, color='green',
                    label=f'Faixa alvo ({_low}–{_high})')
            ax.axhline(y=_low,  color='red', linestyle='--', alpha=0.5, linewidth=1)
            ax.axhline(y=_high, color='red', linestyle='--', alpha=0.5, linewidth=1)

            ax.set_title(subtitle, fontsize=11)
            ax.set_xlabel("Data do Teste")
            ax.set_ylabel("INR")
            ax.grid(True, alpha=0.4)
            ax.tick_params(axis='x', rotation=45)
            ax.legend(loc='upper right', fontsize=9)

        plt.tight_layout()
        plt.show()