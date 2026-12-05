import {useEffect, useMemo, useState} from 'react';
import {AlertDialog} from '@astryxdesign/core/AlertDialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Grid} from '@astryxdesign/core/Grid';
import {Heading, Text} from '@astryxdesign/core/Text';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {List} from '@astryxdesign/core/List';
import {Item} from '@astryxdesign/core/Item';
import {MetadataList, MetadataListItem} from '@astryxdesign/core/MetadataList';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {Section} from '@astryxdesign/core/Section';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {
  api,
  formatDate,
  formatInt,
  formatScore,
  type HistoryEntry,
  type HistoryResponse,
  type ProfilePayload,
} from '../lib/api';

type StoredRow = Record<string, unknown>;

function HistoryEntryView({
  entry,
  onRefresh,
}: {
  entry: HistoryEntry;
  onRefresh: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [error, setError] = useState('');

  const resultRows: StoredRow[] = entry.results.map(result => ({
    id: `${entry.id}-${result.rank}`,
    rank: result.rank,
    newid: String(result.newid),
    title: result.title || '(untitled)',
    score: formatScore(result.score),
    relevant: result.relevant ? 'Yes' : '',
    classes: result.classes.join(', '),
  }));

  const columns: Array<TableColumn<StoredRow>> = [
    {key: 'rank', header: 'Rank', width: proportional(0.4), align: 'end', renderCell: row => (
      <Text type="code" hasTabularNumbers>{String(row.rank)}</Text>
    )},
    {key: 'newid', header: 'NEWID', width: proportional(0.6), renderCell: row => (
      <Text type="code">{String(row.newid)}</Text>
    )},
    {key: 'title', header: 'Title', width: proportional(2.2), renderCell: row => (
      <Text>{String(row.title)}</Text>
    )},
    {key: 'score', header: 'Score', width: proportional(0.8), align: 'end', renderCell: row => (
      <Text type="code" hasTabularNumbers>{String(row.score)}</Text>
    )},
    {key: 'relevant', header: 'Relevant', width: proportional(0.5), renderCell: row => (
      <Text type="supporting">{String(row.relevant) || '—'}</Text>
    )},
    {key: 'classes', header: 'Classes', width: proportional(1.1), renderCell: row => (
      <Text type="code" color="secondary">{String(row.classes) || '—'}</Text>
    )},
  ];

  const save = async () => {
    setBusy(true);
    setError('');
    try {
      await api(`/api/history/${encodeURIComponent(entry.id)}/save`, {method: 'POST', body: '{}'});
      await onRefresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not save this search.');
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    setBusy(true);
    setError('');
    try {
      await api(`/api/history/${encodeURIComponent(entry.id)}`, {method: 'DELETE'});
      setDeleteOpen(false);
      await onRefresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not delete this search.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <Section padding={0} paddingInline={4} dividers={['top']}>
      <VStack gap={3} paddingBlockStart={4} paddingBlockEnd={4}>
        {error ? <Banner status="error" title={error} collapsible={false} /> : null}
        <HStack gap={4} justify="between" align="start" wrap="wrap">
          <VStack gap={1}>
            <Heading level={3}>{entry.query_raw}</Heading>
            <Text type="supporting" color="secondary">
              {formatDate(entry.date)} · {entry.params.model} · {entry.params.matching} · K {formatInt(entry.params.K)} · {entry.saved ? 'Saved' : 'Not saved'}
              {entry.p_at_k != null ? ` · P@K ${entry.p_at_k.toFixed(4)}` : ''}
            </Text>
          </VStack>
          <HStack gap={2} wrap="wrap">
            <Button label="Reopen" variant="secondary" size="sm" href={`/search?history=${encodeURIComponent(entry.id)}`} />
            {!entry.saved ? (
              <Button label="Save" variant="secondary" size="sm" isLoading={busy} onClick={save} />
            ) : null}
            <Button
              label="CSV"
              variant="secondary"
              size="sm"
              href={`/api/history/${encodeURIComponent(entry.id)}/download?format=csv`}
            />
            <Button
              label="JSON"
              variant="secondary"
              size="sm"
              href={`/api/history/${encodeURIComponent(entry.id)}/download?format=json`}
            />
            <Button
              label="Delete"
              variant="destructive"
              size="sm"
              onClick={() => setDeleteOpen(true)}
            />
          </HStack>
        </HStack>

        <Collapsible
          trigger={<HStack className="collapsible-trigger" align="center"><Text type="label">View {entry.results.length} stored results</Text></HStack>}
          defaultIsOpen={false}
        >
          <Section padding={0} variant="transparent">
            <Table
              data={resultRows}
              columns={columns}
              idKey="id"
              density="compact"
              dividers="grid"
              textOverflow="truncate"
              emptyState={<Text type="supporting">No stored results.</Text>}
            />
          </Section>
        </Collapsible>

        {entry.downloads.length ? (
          <VStack gap={2}>
            <Text type="label">Downloads</Text>
            <List hasDividers edge="flush">
              {entry.downloads.map((download, index) => (
                <Item
                  as="li"
                  key={`${entry.id}-download-${index}`}
                  label={`${download.format.toUpperCase()} · ${download.file}`}
                  description={formatDate(download.date)}
                />
              ))}
            </List>
          </VStack>
        ) : null}
      </VStack>

      <AlertDialog
        isOpen={deleteOpen}
        onOpenChange={setDeleteOpen}
        title="Delete this search?"
        description="The search and its download log will be removed from your history."
        actionLabel="Delete search"
        cancelLabel="Keep search"
        actionVariant="destructive"
        isActionLoading={busy}
        onAction={remove}
      />
    </Section>
  );
}

export function AccountPage({mode}: {mode: 'profile' | 'saved'}) {
  const [profile, setProfile] = useState<ProfilePayload | null>(null);
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = useMemo(() => async () => {
    setError('');
    try {
      const [profileData, historyData] = await Promise.all([
        api<ProfilePayload>('/api/profile'),
        api<HistoryResponse>(mode === 'saved' ? '/api/saved' : '/api/history'),
      ]);
      setProfile(profileData);
      setEntries(historyData.entries);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load your account.');
    } finally {
      setLoading(false);
    }
  }, [mode]);

  useEffect(() => {
    void load();
  }, [load]);

  const weights = Object.entries(profile?.profile.term_weights ?? {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 30);
  const interests = Object.entries(profile?.profile.class_interest ?? {})
    .sort((a, b) => b[1] - a[1]);
  const relevantDocs = profile?.profile.relevant_docs ?? [];

  return (
    <VStack gap={5}>
      <VStack gap={1}>
        <Heading level={1}>{mode === 'saved' ? 'Saved searches' : 'Profile'}</Heading>
        <Text type="body" color="secondary" className="page-intro">
          {mode === 'saved'
            ? 'Saved searches can be reopened from their stored results without recomputing a query.'
            : 'Your search history, relevance trail and download log.'}
        </Text>
      </VStack>

      {error ? <Banner status="error" title="Account error" description={error} collapsible={false} /> : null}

      {mode === 'profile' && profile ? (
        <Section padding={0} paddingInline={4} dividers={['top']}>
          <VStack gap={5} paddingBlockStart={4} paddingBlockEnd={4}>
            <MetadataList orientation="horizontal">
              <MetadataListItem label="History entries">{formatInt(profile.history_count)}</MetadataListItem>
              <MetadataListItem label="Saved searches">{formatInt(profile.saved_count)}</MetadataListItem>
              <MetadataListItem label="Relevant documents">{formatInt(relevantDocs.length)}</MetadataListItem>
            </MetadataList>

            <VStack gap={2}>
              <Heading level={2}>Term weights</Heading>
              {weights.length ? (
                <Grid columns={{minWidth: 160, max: 4}} gap={2}>
                  {weights.map(([term, weight]) => (
                    <HStack justify="between" gap={2} key={term}>
                      <Text type="code">{term}</Text>
                      <Text type="code" color="secondary" hasTabularNumbers>{weight.toFixed(3)}</Text>
                    </HStack>
                  ))}
                </Grid>
              ) : <Text type="supporting" color="secondary">No repeated query terms yet.</Text>}
            </VStack>

            <VStack gap={2}>
              <Heading level={2}>Class interest</Heading>
              {interests.length ? (
                <VStack gap={2}>
                  {interests.map(([name, value]) => (
                    <ProgressBar
                      key={name}
                      label={name}
                      value={value * 100}
                      max={100}
                      hasValueLabel
                    />
                  ))}
                </VStack>
              ) : <Text type="supporting" color="secondary">No relevant documents yet.</Text>}
            </VStack>

            <VStack gap={2}>
              <Heading level={2}>Relevant documents</Heading>
              {relevantDocs.length ? (
                <HStack gap={3} wrap="wrap">
                  {relevantDocs.map(value => <Text type="code" key={String(value)}>{String(value)}</Text>)}
                </HStack>
              ) : <Text type="supporting" color="secondary">None yet.</Text>}
            </VStack>
          </VStack>
        </Section>
      ) : null}

      <VStack gap={0}>
        {mode === 'saved' ? null : <Heading level={2}>History</Heading>}
        {loading ? (
          <Text type="supporting" color="secondary">Loading…</Text>
        ) : entries.length === 0 ? (
          <EmptyState
            title={mode === 'saved' ? 'No saved searches' : 'No search history yet'}
            description={mode === 'saved'
              ? 'Save a search from the results page to keep it here.'
              : 'Run a search and save it to start your history.'}
            isCompact
          />
        ) : (
          <VStack gap={0}>
            {entries.map(entry => (
              <HistoryEntryView key={entry.id} entry={entry} onRefresh={load} />
            ))}
          </VStack>
        )}
      </VStack>
    </VStack>
  );
}
