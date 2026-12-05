import {useCallback, useEffect, useMemo, useState} from 'react';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading, Text} from '@astryxdesign/core/Text';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {List} from '@astryxdesign/core/List';
import {Item} from '@astryxdesign/core/Item';
import {NumberInput} from '@astryxdesign/core/NumberInput';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {Section} from '@astryxdesign/core/Section';
import {Selector} from '@astryxdesign/core/Selector';
import {Step, Stepper} from '@astryxdesign/core/Stepper';
import {Tab, TabList} from '@astryxdesign/core/TabList';
import {Table, pixel, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {useMediaQuery} from '../lib/useMediaQuery';
import {
  api,
  formatInt,
  type AppState,
  type DatasetSummary,
  type GridData,
  type InvertedPage,
  type Job,
  type Settings,
  type SettingsPayload,
  type TableInfo,
  type Session,
} from '../lib/api';

type MatrixRow = Record<string, unknown>;

function TabButton({tab, setTab}: {tab: 'index' | 'settings'; setTab: (tab: 'index' | 'settings') => void}) {
  return (
    <TabList
      role="tablist"
      aria-label="Admin sections"
      value={tab}
      onChange={value => setTab(value as 'index' | 'settings')}
      hasDivider
    >
      <Tab id="admin-index-tab" value="index" label="Index" panelId="admin-index-panel" />
      <Tab id="admin-settings-tab" value="settings" label="Settings" panelId="admin-settings-panel" />
    </TabList>
  );
}

function CorpusSection({
  state,
  dataset,
  loading,
  onLoad,
}: {
  state: AppState | null;
  dataset: DatasetSummary | null;
  loading: boolean;
  onLoad: () => void;
}) {
  const classCounts = dataset?.class_counts ?? state?.class_counts ?? {};
  const selectedClasses = (state?.classes?.length ? state.classes : dataset?.classes ?? []);
  const classes = selectedClasses.length
    ? selectedClasses.map(name => [name, classCounts[name] ?? 0] as const)
    : Object.entries(classCounts).sort((a, b) => b[1] - a[1]).slice(0, 10);
  const documents = dataset?.documents ?? state?.loaded_documents ?? 0;
  const fullDocuments = dataset?.full_documents ?? state?.full_document_count ?? 0;
  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={3} paddingBlockStart={4} paddingBlockEnd={4}>
        <HStack gap={4} justify="between" align="start" wrap="wrap">
          <VStack gap={1}>
            <Heading level={2}>Corpus</Heading>
            <Text type="body" color="secondary" className="page-intro">
              Load the working corpus before generating an index. The selected classes
              remain part of the evaluation ground truth.
            </Text>
          </VStack>
          <Button
            label={loading ? 'Loading corpus…' : 'Load corpus'}
            variant={documents ? 'secondary' : 'primary'}
            isLoading={loading}
            onClick={onLoad}
          />
        </HStack>

        {documents ? (
          <VStack gap={3}>
            <HStack gap={6} wrap="wrap">
              <Text type="label" color="secondary">Full collection <Text type="code" hasTabularNumbers>{formatInt(fullDocuments)}</Text></Text>
              {dataset ? (
                <>
                  <Text type="label" color="secondary">SGM files <Text type="code" hasTabularNumbers>{formatInt(dataset.files)}</Text></Text>
                  <Text type="label" color="secondary">Empty texts <Text type="code" hasTabularNumbers>{formatInt(dataset.empty_text)}</Text></Text>
                </>
              ) : null}
            </HStack>
            <VStack gap={2}>
              <Text type="label">Class distribution · selected classes</Text>
              <HStack gap={4} wrap="wrap">
                {classes.map(([name, count]) => (
                  <HStack key={name} gap={1}>
                    <Text type="code">{name}</Text>
                    <Text type="code" color="secondary" hasTabularNumbers>{formatInt(count)}</Text>
                  </HStack>
                ))}
              </HStack>
            </VStack>
          </VStack>
        ) : (
          <Text type="supporting" color="secondary">No working corpus is loaded in memory.</Text>
        )}
      </VStack>
    </Section>
  );
}

function PreprocessingSection() {
  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={3} paddingBlockStart={4} paddingBlockEnd={4}>
        <Heading level={2}>Preprocessing</Heading>
        <Text type="body" color="secondary" className="page-intro">
          The builder applies the same fixed sequence to documents and queries.
        </Text>
        <List hasDividers>
          <Item as="li" label="1 · Tag cleaning" />
          <Item as="li" label="2 · Normalization" />
          <Item as="li" label="3 · Stopword removal" />
          <Item as="li" label="4 · Porter stemming" />
        </List>
      </VStack>
    </Section>
  );
}

function IndexSection({
  state,
  dataset,
  settings,
  job,
  progress,
  busy,
  onGenerate,
  onRefresh,
}: {
  state: AppState | null;
  dataset: DatasetSummary | null;
  settings: Settings | null;
  job: Job | null;
  progress: number;
  busy: boolean;
  onGenerate: () => void;
  onRefresh: () => void;
}) {
  const hasCorpus = Boolean(dataset?.documents ?? state?.loaded_documents);
  const indexReady = Boolean(state?.index_ready);
  const indexName = settings?.index ?? state?.settings.index ?? 'default';
  const stage = job?.stage ?? (indexReady ? 'Ready' : 'Not started');
  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={3} paddingBlockStart={4} paddingBlockEnd={4}>
        <HStack gap={4} justify="between" align="start" wrap="wrap">
          <VStack gap={1}>
            <Heading level={2}>Index</Heading>
            <Text type="body" color="secondary" className="page-intro">
              Generate the four models and three representations in the configured index.
            </Text>
          </VStack>
          <Button
            label={busy ? 'Generating…' : 'Generate indexes'}
            variant="primary"
            isLoading={busy}
            isDisabled={!hasCorpus}
            onClick={onGenerate}
          />
        </HStack>

        {job?.status === 'failed' ? (
          <Banner status="error" title="Index generation failed" description={job.error || 'Unknown error.'} collapsible={false} />
        ) : null}
        {job?.status === 'done' ? (
          <Banner
            status="success"
            title="Index generated"
            description={`${formatInt(job.document_count ?? state?.document_count ?? 0)} documents · ${formatInt(job.vocabulary_size ?? state?.vocabulary_size ?? 0)} terms.`}
            collapsible={false}
          />
        ) : null}

        {busy || job?.status === 'queued' || job?.status === 'running' ? (
          <ProgressBar label="Generation progress" value={progress} max={100} hasValueLabel />
        ) : null}
        {busy || job ? (
          <Text type="supporting" color="secondary" role="status" aria-live="polite">
            {stage} · index {indexName}
          </Text>
        ) : null}

        <HStack gap={4} justify="between" wrap="wrap">
          <Text type="label" color="secondary">Vocabulary <Text type="code" hasTabularNumbers>{formatInt(state?.vocabulary_size ?? 0)}</Text></Text>
          {indexReady ? (
            <Button label="Refresh index metadata" variant="secondary" size="sm" onClick={onRefresh} />
          ) : null}
        </HStack>
      </VStack>
    </Section>
  );
}

function Pager({
  label,
  from,
  to,
  total,
  onPrevious,
  onNext,
  hasPrevious,
}: {
  label: string;
  from: number;
  to: number;
  total: number;
  onPrevious: () => void;
  onNext: () => void;
  hasPrevious: boolean;
}) {
  return (
    <HStack gap={2} align="center" wrap="wrap" className="table-pager">
      <Text type="supporting" color="secondary">{label}</Text>
      <Button label="Previous" variant="secondary" size="sm" isDisabled={!hasPrevious} onClick={onPrevious} />
      <Text type="supporting" color="secondary">
        {total ? `${formatInt(from)}–${formatInt(to)} / ${formatInt(total)}` : '0'}
      </Text>
      <Button label="Next" variant="secondary" size="sm" isDisabled={to >= total} onClick={onNext} />
    </HStack>
  );
}

function InspectSection({state}: {state: AppState | null}) {
  const [tables, setTables] = useState<TableInfo[]>([]);
  const [tableKey, setTableKey] = useState('');
  const [rowOffset, setRowOffset] = useState(0);
  const [colOffset, setColOffset] = useState(0);
  const [listOffset, setListOffset] = useState(0);
  const [grid, setGrid] = useState<GridData | null>(null);
  const [listPage, setListPage] = useState<InvertedPage | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const rowCount = 25;
  const colCount = 12;
  const pageSize = 100;

  const selected = useMemo(() => {
    const [model, representation] = tableKey.split('|');
    return {model, representation};
  }, [tableKey]);
  const isInverted = selected.representation === 'inverted';

  useEffect(() => {
    if (!state?.index_ready) {
      setTables([]);
      setTableKey('');
      setGrid(null);
      setListPage(null);
      return;
    }
    let active = true;
    api<TableInfo[]>('/api/tables')
      .then(items => {
        if (!active) return;
        setTables(items);
        setTableKey(current => {
          if (current && items.some(item => `${item.model}|${item.representation}` === current)) return current;
          const first = items.find(item => item.model === 'BoW' && item.representation === 'docs_terms') ?? items[0];
          return first ? `${first.model}|${first.representation}` : '';
        });
      })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Could not load tables.'); });
    return () => { active = false; };
  }, [state?.index_ready]);

  useEffect(() => {
    setRowOffset(0);
    setColOffset(0);
    setListOffset(0);
  }, [tableKey]);

  useEffect(() => {
    if (!selected.model || !selected.representation) return;
    let active = true;
    setLoading(true);
    setError('');
    const request = isInverted
      ? api<InvertedPage>(`/api/tables/${encodeURIComponent(selected.model)}/inverted?offset=${listOffset}&limit=${pageSize}`)
      : api<GridData>(`/api/grid/${encodeURIComponent(selected.model)}/${encodeURIComponent(selected.representation)}?row_offset=${rowOffset}&row_count=${rowCount}&col_offset=${colOffset}&col_count=${colCount}`);
    request
      .then(data => {
        if (!active) return;
        if (isInverted) setListPage(data as InvertedPage);
        else setGrid(data as GridData);
      })
      .catch(cause => { if (active) setError(cause instanceof Error ? cause.message : 'Could not load the table.'); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [selected.model, selected.representation, isInverted, rowOffset, colOffset, listOffset]);

  const tableOptions = tables.map(item => ({
    value: `${item.model}|${item.representation}`,
    label: `${item.model} · ${item.representation}`,
  }));

  const matrixRows: MatrixRow[] = grid
    ? grid.row_labels.map((label, rowIndex) => {
        const row: MatrixRow = {__id: `${rowIndex}-${label}`, __label: label};
        grid.col_labels.forEach((column, columnIndex) => {
          row[`c${columnIndex}`] = grid.values[rowIndex]?.[columnIndex] ?? 0;
        });
        return row;
      })
    : [];

  const matrixColumns: Array<TableColumn<MatrixRow>> = [
    {key: '__label', header: 'Document / term', width: proportional(1, {minWidth: 150}), renderCell: row => (
      <Text type="code">{String(row.__label)}</Text>
    )},
    ...Array.from({length: grid?.col_labels.length ?? 0}, (_, index): TableColumn<MatrixRow> => ({
      key: `c${index}`,
      header: grid?.col_labels[index] ?? '',
      width: proportional(0.8, {minWidth: 88}),
      align: 'end',
      renderCell: row => {
        const value = Number(row[`c${index}`] ?? 0);
        return value === 0
          ? <Text type="code" color="secondary">0</Text>
          : <Text type="code" hasTabularNumbers weight="semibold">{value.toFixed(4)}</Text>;
      },
    })),
  ];

  const invertedColumns: Array<TableColumn<Record<string, unknown>>> = [
    {key: 'row', header: 'Term', width: proportional(1, {minWidth: 160}), renderCell: row => <Text type="code">{String(row.row)}</Text>},
    {key: 'col', header: 'Document', width: proportional(1, {minWidth: 120}), renderCell: row => <Text type="code">{String(row.col)}</Text>},
    {key: 'weight', header: 'Weight', width: proportional(0.6), align: 'end', renderCell: row => <Text type="code" hasTabularNumbers>{Number(row.weight).toFixed(6)}</Text>},
  ];
  const invertedRows: Array<Record<string, unknown>> = (listPage?.items ?? []).map((item, index) => ({...item, id: `${item.row}-${item.col}-${index}`}));
  const gridTotal = grid ? grid.rows * grid.cols : 0;
  const rowFrom = grid ? (grid.rows ? grid.row_offset + 1 : 0) : 0;
  const rowTo = grid ? Math.min(grid.row_offset + grid.row_labels.length, grid.rows) : 0;
  const colFrom = grid ? (grid.cols ? grid.col_offset + 1 : 0) : 0;
  const colTo = grid ? Math.min(grid.col_offset + grid.col_labels.length, grid.cols) : 0;

  if (!state?.index_ready) {
    return (
      <Section padding={0} paddingInline={4} dividers={['top']}>
        <EmptyState
          title="No index to inspect"
          description="Load the corpus and generate an index first."
          isCompact
        />
      </Section>
    );
  }

  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={3} paddingBlockStart={4} paddingBlockEnd={4}>
        <HStack gap={4} justify="between" align="end" wrap="wrap">
          <VStack gap={1}>
            <Heading level={2}>Inspect</Heading>
            <Text type="body" color="secondary">The twelve tables are available at one level.</Text>
          </VStack>
          <Selector
            label="Table"
            value={tableKey}
            options={tableOptions}
            onChange={setTableKey}
            width={300}
          />
        </HStack>
        {error ? <Banner status="error" title="Table unavailable" description={error} collapsible={false} /> : null}
        {isInverted ? (
          <VStack gap={3}>
            <Pager
              label={`${selected.model} · inverted · ${formatInt(listPage?.items.length ?? 0)} rows`}
              from={(listPage?.offset ?? 0) + 1}
              to={Math.min((listPage?.offset ?? 0) + (listPage?.items.length ?? 0), listPage?.total ?? 0)}
              total={listPage?.total ?? 0}
              hasPrevious={(listPage?.offset ?? 0) > 0}
              onPrevious={() => setListOffset(Math.max(0, (listPage?.offset ?? 0) - pageSize))}
              onNext={() => setListOffset((listPage?.offset ?? 0) + pageSize)}
            />
            <Table
                aria-label={`${selected.model} ${selected.representation} postings`}
                data={invertedRows}
                columns={invertedColumns}
                idKey="id"
                density="compact"
                dividers="grid"
                hasHover
                textOverflow="truncate"
                emptyState={<EmptyState title="No postings" isCompact />}
              />
            </VStack>
        ) : (
          <VStack gap={3}>
            <HStack gap={2} align="center" wrap="wrap">
              <Pager
                label="Rows"
                from={rowFrom}
                to={rowTo}
                total={grid?.rows ?? 0}
                hasPrevious={(grid?.row_offset ?? 0) > 0}
                onPrevious={() => setRowOffset(Math.max(0, (grid?.row_offset ?? 0) - rowCount))}
                onNext={() => setRowOffset((grid?.row_offset ?? 0) + rowCount)}
              />
              <Text type="supporting" color="secondary">
                {grid ? `Columns ${formatInt(colFrom)}–${formatInt(colTo)} of ${formatInt(grid.cols)} · ${formatInt(gridTotal)} cells` : ''}
              </Text>
            </HStack>
            <Table
                aria-label={`${selected.model} ${selected.representation} matrix`}
                data={matrixRows}
                columns={matrixColumns}
                idKey="__id"
                density="compact"
                dividers="grid"
                hasHover
                textOverflow="truncate"
                rowIndexStart={rowFrom}
                rowCount={grid?.rows}
                emptyState={<EmptyState title="No table data" isCompact />}
              />
            <Pager
              label="Columns"
              from={colFrom}
              to={colTo}
              total={grid?.cols ?? 0}
              hasPrevious={(grid?.col_offset ?? 0) > 0}
              onPrevious={() => setColOffset(Math.max(0, (grid?.col_offset ?? 0) - colCount))}
              onNext={() => setColOffset((grid?.col_offset ?? 0) + colCount)}
            />
          </VStack>
        )}
        {loading ? <Text type="supporting" color="secondary">Loading table…</Text> : null}
      </VStack>
    </Section>
  );
}

function SettingsForm({
  payload,
  onSaved,
}: {
  payload: SettingsPayload;
  onSaved: (payload: SettingsPayload) => void;
}) {
  const [form, setForm] = useState<Settings>(payload.settings);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    setForm(payload.settings);
  }, [payload]);

  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setForm(previous => ({...previous, [key]: value}));
  };

  const save = async () => {
    setSaving(true);
    setError('');
    setMessage('');
    try {
      const result = await api<{settings: Settings}>('/api/settings/search', {
        method: 'PUT',
        body: JSON.stringify(form),
      });
      setForm(result.settings);
      setMessage('Search settings saved.');
      onSaved({...payload, settings: result.settings});
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not save settings.');
    } finally {
      setSaving(false);
    }
  };

  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={4} paddingBlockStart={4} paddingBlockEnd={4}>
        <VStack gap={1}>
          <Heading level={2}>Settings</Heading>
          <Text type="body" color="secondary" className="page-intro">
            These values are saved to the shared search configuration and used by every search.
          </Text>
        </VStack>
        {error ? <Banner status="error" title="Settings not saved" description={error} collapsible={false} /> : null}
        {message ? <Banner status="success" title={message} collapsible={false} /> : null}
        <form className="settings-form" onSubmit={event => { event.preventDefault(); void save(); }}>
          <VStack gap={4}>
            <HStack gap={4} wrap="wrap">
              <Selector
                label="Saved index"
                value={form.index}
                options={payload.indexes.map(index => ({
                  value: index.name,
                  label: `${index.name} (${formatInt(index.document_count)} docs)`,
                }))}
                onChange={value => set('index', value)}
                width={320}
              />
              <Selector
                label="Weighting model"
                value={form.model}
                options={payload.models.map(model => ({value: model, label: model}))}
                onChange={value => set('model', value)}
                width={240}
              />
              <Selector
                label="Matching function"
                value={form.matching}
                options={payload.matching.map(matching => ({value: matching, label: matching}))}
                onChange={value => set('matching', value)}
                width={240}
              />
            </HStack>
            <HStack gap={4} wrap="wrap">
              <NumberInput
                label="Maximum distinct terms"
                value={form.max_query_terms}
                onChange={value => set('max_query_terms', value)}
                min={1}
                max={100}
                isIntegerOnly
                width={220}
              />
              <Selector
                label="When exceeded"
                value={form.on_exceed}
                options={[
                  {value: 'truncate', label: 'Truncate and report'},
                  {value: 'refuse', label: 'Refuse with an error'},
                ]}
                onChange={value => set('on_exceed', value)}
                width={260}
              />
              <NumberInput
                label="K (results displayed)"
                value={form.k}
                onChange={value => set('k', value)}
                min={1}
                max={100}
                isIntegerOnly
                width={210}
              />
            </HStack>
            <Button label="Save settings" variant="primary" type="submit" isLoading={saving} />
          </VStack>
        </form>
      </VStack>
    </Section>
  );
}

export function AdminPage({
  session,
  state,
  refreshState,
}: {
  session: Session | null;
  state: AppState | null;
  refreshState: () => Promise<void>;
}) {
  const queryTab = new URLSearchParams(window.location.search).get('tab');
  const [tab, setTab] = useState<'index' | 'settings'>(queryTab === 'settings' ? 'settings' : 'index');
  const compact = useMediaQuery('(max-width: 43.75rem)');
  const [settingsPayload, setSettingsPayload] = useState<SettingsPayload | null>(null);
  const [dataset, setDataset] = useState<DatasetSummary | null>(null);
  const [loadingCorpus, setLoadingCorpus] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [progress, setProgress] = useState(0);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState('');
  const [loadingSettings, setLoadingSettings] = useState(true);

  const loadSettings = useCallback(async () => {
    try {
      setSettingsPayload(await api<SettingsPayload>('/api/settings/search'));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load search settings.');
    } finally {
      setLoadingSettings(false);
    }
  }, []);

  useEffect(() => {
    if (session?.role === 'admin') void loadSettings();
  }, [session?.role, loadSettings]);

  useEffect(() => {
    window.history.replaceState(null, '', tab === 'settings' ? '/?tab=settings' : '/');
  }, [tab]);

  const activeStep = tab === 'settings'
    ? 4
    : state?.index_ready
      ? 3
      : state?.loaded_documents
        ? 2
        : 0;

  const loadCorpus = async () => {
    setLoadingCorpus(true);
    setError('');
    try {
      const result = await api<DatasetSummary>('/api/dataset/load', {method: 'POST', body: '{}'});
      setDataset(result);
      await refreshState();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load the corpus.');
    } finally {
      setLoadingCorpus(false);
    }
  };

  const generate = async () => {
    setGenerating(true);
    setError('');
    setJob(null);
    setProgress(0);
    try {
      const indexName = settingsPayload?.settings.index ?? state?.settings.index ?? 'default';
      const {job_id} = await api<{job_id: string}>('/api/index/generate', {
        method: 'POST',
        body: JSON.stringify({index_name: indexName}),
      });
      let current: Job;
      do {
        await new Promise(resolve => setTimeout(resolve, 500));
        current = await api<Job>(`/api/jobs/${encodeURIComponent(job_id)}`);
        setJob(current);
        setProgress(current.total ? Math.round((current.done / current.total) * 100) : 0);
      } while (current.status === 'queued' || current.status === 'running');
      if (current.status === 'done') {
        setProgress(100);
        await Promise.all([refreshState(), loadSettings()]);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not generate the index.');
    } finally {
      setGenerating(false);
    }
  };

  if (!session || session.role !== 'admin') {
    return <EmptyState title="Administrator access required" description="This page is available to administrators only." />;
  }

  return (
    <VStack gap={5}>
      <VStack gap={1}>
        <Heading level={1}>Admin</Heading>
        <Text type="body" color="secondary" className="page-intro">
          Work through the index sequence, then inspect the tables or adjust the shared
          search settings.
        </Text>
      </VStack>

      <Stepper
        activeStep={activeStep}
        orientation={compact ? 'vertical' : 'horizontal'}
        label="Admin sequence"
        horizontalOptions={{minimumStepWidth: 132, collapsedVariant: 'withLabel'}}
      >
        <Step
          step={0}
          label="Corpus"
          description={state?.loaded_documents ? 'Corpus loaded' : 'Load documents'}
          status={state?.loaded_documents ? 'success' : 'warning'}
        />
        <Step step={1} label="Preprocessing" description="Fixed sequence" status="success" />
        <Step
          step={2}
          label="Index"
          description="4 models · 3 views"
          status={state?.index_ready ? 'success' : 'warning'}
        />
        <Step step={3} label="Inspect" description="Table browser" />
        <Step step={4} label="Settings" description="Search parameters" />
      </Stepper>

      <TabButton tab={tab} setTab={setTab} />

      {error ? <Banner status="error" title="Admin action failed" description={error} collapsible={false} /> : null}

      <VStack
        id="admin-index-panel"
        role="tabpanel"
        aria-labelledby="admin-index-tab"
        hidden={tab !== 'index'}
        gap={0}
        tabIndex={0}
      >

          <CorpusSection
            state={state}
            dataset={dataset}
            loading={loadingCorpus}
            onLoad={loadCorpus}
          />
          <PreprocessingSection />
          <IndexSection
            state={state}
            dataset={dataset}
            settings={settingsPayload?.settings ?? null}
            job={job}
            progress={progress}
            busy={generating}
            onGenerate={generate}
            onRefresh={() => { void refreshState(); void loadSettings(); }}
          />
          <InspectSection state={state} />
        
      </VStack>

      <VStack
        id="admin-settings-panel"
        role="tabpanel"
        aria-labelledby="admin-settings-tab"
        hidden={tab !== 'settings'}
        gap={4}
        tabIndex={0}
      >

        {loadingSettings || !settingsPayload ? (
          <Text type="supporting" color="secondary">Loading settings…</Text>
        ) : (
          <SettingsForm
            payload={settingsPayload}
            onSaved={next => {
              setSettingsPayload(next);
              void refreshState();
            }}
          />
        )}

      </VStack>
    </VStack>
  );
}
