# Notas de progresso — EP3

## STATUS: CONCLUÍDO (19/07/2026)

Todas as etapas foram executadas com sucesso após a liberação de rede:

1. ✅ Dependências instaladas (scikit-learn 1.7.2, weasyprint 69.0).
2. ✅ Experimentos completos (20 configurações: 4 LR + 10 DT + 6 RF).
   Execução incremental com checkpoints (`scripts/rodar_incremental.py` +
   `scripts/rf_chunk.py`) por causa do limite de 45 s por chamada.
   Campeão: Random Forest (profundidade livre, min_samples_leaf=5).
   Teste: F1 fatal 0,391 · acur. bal. 0,684 · AUC 0,830.
3. ✅ Relatório escrito e PDF gerado: `report/relatorio.pdf` (8 páginas,
   weasyprint, mesmo estilo do EP2). Seções: Introdução; Materiais e
   Métodos; Resultados; Discussão; Conclusão.
4. ✅ README.md atualizado (instruções uv e pip, caminho normal e incremental).
5. ✅ Verificação final: 19 números do relatório conferidos contra os CSVs
   de outputs/tables — todos corretos. PDF com 8 páginas (limite: 10).

## Observações técnicas da execução

- Correção aplicada em `features.py`: AgrupadorTopN ganhou
  `get_feature_names_out` (necessário para nomear importâncias/coeficientes).
- `outputs/checkpoints/` contém artefatos intermediários (joblib, ~130 MB);
  podem ser apagados sem afetar o relatório.
- Para entrega no eDisciplinas: renomear `report/relatorio.pdf` para
  `No_USP.pdf` (número USP de quem submete).
