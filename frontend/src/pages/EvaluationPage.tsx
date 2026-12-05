import {useEffect, useMemo, useState} from 'react';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading, Text} from '@astryxdesign/core/Text';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {proportional, Table, type TableColumn} from '@astryxdesign/core/Table';
import {
  api,
  formatDate,
  formatMetric,
  type EvaluationData,
  type EvaluationRow,
} from '../lib/api';

type AgreementRow = Record<string, unknown>;
type ComparisonRow = Record<string, unknown>;

function formatAgreement(value: unknown, key: string): string {
  const text = String(value ?? '');
  if (text === '') return '';
  if (key === 'absolute_difference') {
    const number = Number(text);
    if (number === 0) return '0';
    return Number.isFinite(number) ? number.toExponential(2) : text;
  }
  if (key === 'ours' || key === 'reference') {
    const number = Number(text);
    return Number.isFinite(number) ? number.toFixed(4) : text;
  }
  return text;
}

function metricFromString(value: unknown): string {
  if (value == null || value === '') return 'N/A';
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(4) : 'N/A';
}

export function EvaluationPage() {
  const [data, setData] = useState<EvaluationData | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api<EvaluationData>('/api/evaluation/overview')
      .then(setData)
      .catch(cause => setError(cause instanceof Error ? cause.message : 'Could not load evaluation reports.'))
      .finally(() => setLoading(false));
  }, []);

  const summaryColumns: Array<TableColumn<EvaluationRow & Record<string, unknown>>> = [
    {key: 'configuration', header: 'Configuration', width: proportional(1.7, {minWidth: 160}), renderCell: row => <Text type="code">{row.configuration}</Text>},
    {key: 'form', header: 'Form', renderCell: row => <Text type="code">{row.form}</Text>},
    {key: 'MAP', header: 'MAP', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row.MAP)}</Text>},
    {key: 'P@10', header: 'P@10', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row['P@10'])}</Text>},
    {key: 'R@20', header: 'R@20', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row['R@20'])}</Text>},
    {key: 'F@20', header: 'F@20', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row['F@20'])}</Text>},
    {key: 'R-precision', header: 'R-precision', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row['R-precision'])}</Text>},
    {key: 'MRR', header: 'MRR', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row.MRR)}</Text>},
    {key: 'nDCG@10', header: 'nDCG@10', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{formatMetric(row['nDCG@10'])}</Text>},
  ];

  const agreementRows = useMemo<AgreementRow[]>(
    () => (data?.agreement ?? []).map((row, index) => ({...row, __id: `agreement-${index}`})),
    [data],
  );
  const agreementColumns = useMemo<Array<TableColumn<AgreementRow>>>(() => {
    const keys = Array.from(new Set(agreementRows.flatMap(row => Object.keys(row)))).filter(key => key !== '__id');
    return keys.map(key => ({
      key,
      header: key.replaceAll('_', ' '),
      renderCell: (row: AgreementRow) => <Text type="code">{formatAgreement(row[key], key)}</Text>,
    }));
  }, [agreementRows]);

  const comparisonRows = useMemo<ComparisonRow[]>(
    () => (data?.qnom_comparison ?? []).map((row, index) => ({...row, __id: `comparison-${index}`})),
    [data],
  );
  const comparisonColumns: Array<TableColumn<ComparisonRow>> = [
    {key: 'configuration', header: 'Configuration', width: proportional(1.6, {minWidth: 160}), renderCell: row => <Text type="code">{String(row.configuration)}</Text>},
    {key: 'MAP_nom', header: 'MAP nom', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.MAP_nom)}</Text>},
    {key: 'MAP_desc', header: 'MAP desc', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.MAP_desc)}</Text>},
    {key: 'delta_MAP', header: 'Δ MAP', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.delta_MAP)}</Text>},
    {key: 'P@10_nom', header: 'P@10 nom', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row['P@10_nom'])}</Text>},
    {key: 'P@10_desc', header: 'P@10 desc', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row['P@10_desc'])}</Text>},
    {key: 'delta_P@10', header: 'Δ P@10', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row['delta_P@10'])}</Text>},
    {key: 'nDCG_nom', header: 'nDCG nom', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.nDCG_nom)}</Text>},
    {key: 'nDCG_desc', header: 'nDCG desc', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.nDCG_desc)}</Text>},
    {key: 'delta_nDCG', header: 'Δ nDCG', align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{metricFromString(row.delta_nDCG)}</Text>},
  ];

  return (
    <VStack gap={5}>
      <VStack gap={1}>
        <Heading level={1}>Evaluation</Heading>
        <Text type="body" color="secondary" className="page-intro">
          Mean measures, query-level results and the precision/recall figures from the
          saved evaluation run.
        </Text>
      </VStack>

      {error ? <Banner status="error" title="Evaluation unavailable" description={error} collapsible={false} /> : null}

      {loading ? (
        <Text type="supporting" color="secondary">Loading evaluation reports…</Text>
      ) : !data?.available ? (
        <Card padding={4}>
          <EmptyState
            title="No evaluation reports"
            description="Generate the report outputs with python -m app.evaluation, then reload this page."
            isCompact
          />
        </Card>
      ) : (
        <VStack gap={5}>
          <Text type="supporting" color="secondary">
            Generated {data.generated ? formatDate(new Date(data.generated * 1000).toISOString()) : 'unknown date'}
          </Text>

          <Grid columns={{minWidth: 320, max: 2}} gap={3}>
            {data.figures.map(figure => (
              <Card padding={3} key={figure.url}>
                <VStack gap={2}>
                  <img className="evaluation-figure-img" src={figure.url} alt={figure.title} />
                  <Text type="supporting" color="secondary">{figure.title}</Text>
                </VStack>
              </Card>
            ))}
          </Grid>

          <VStack gap={2}>
            <Heading level={2}>Summary</Heading>
            <Table
              data={data.summary as Array<EvaluationRow & Record<string, unknown>>}
              columns={summaryColumns}
              idKey="configuration"
              density="compact"
              dividers="grid"
              textOverflow="truncate"
              emptyState={<EmptyState title="No summary rows" isCompact />}
            />
          </VStack>

          <VStack gap={2}>
            <Heading level={2}>Q-nom vs Q-desc</Heading>
            <Text type="supporting" color="secondary">
              A positive delta means the description form improved the measure over the class name.
            </Text>
            <Table
              data={comparisonRows}
              columns={comparisonColumns}
              idKey="__id"
              density="compact"
              dividers="grid"
              textOverflow="truncate"
              emptyState={<EmptyState title="No Q-nom vs Q-desc table" isCompact />}
            />
          </VStack>

          <VStack gap={2}>
            <Heading level={2}>Project vs trec_eval</Heading>
            {agreementRows.length ? (
              <Table
                data={agreementRows}
                columns={agreementColumns}
                idKey="__id"
                density="compact"
                dividers="grid"
                textOverflow="truncate"
              />
            ) : <Text type="supporting" color="secondary">No agreement table was generated.</Text>}
          </VStack>

          <HStack gap={2} wrap="wrap">
            {data.summary_url ? <Button label="summary.csv" variant="secondary" size="sm" href={data.summary_url} /> : null}
            {data.summary_markdown_url ? <Button label="summary.md" variant="secondary" size="sm" href={data.summary_markdown_url} /> : null}
            {data.qnom_vs_qdesc_url ? <Button label="Q-nom vs Q-desc" variant="secondary" size="sm" href={data.qnom_vs_qdesc_url} /> : null}
            {data.results_url ? <Button label="evaluation_results.json" variant="secondary" size="sm" href={data.results_url} /> : null}
          </HStack>
        </VStack>
      )}
    </VStack>
  );
}
