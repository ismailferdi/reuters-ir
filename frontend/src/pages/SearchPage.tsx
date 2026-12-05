import {useEffect, useState, type FormEvent} from 'react';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {CheckboxInput} from '@astryxdesign/core/CheckboxInput';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Item} from '@astryxdesign/core/Item';
import {List} from '@astryxdesign/core/List';
import {Heading, Text} from '@astryxdesign/core/Text';
import {HStack, StackItem, VStack} from '@astryxdesign/core/Stack';
import {Selector} from '@astryxdesign/core/Selector';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VisuallyHidden} from '@astryxdesign/core/VisuallyHidden';
import {
  api,
  formatInt,
  formatScore,
  type AppState,
  type HistoryEntry,
  type SearchOptions,
  type SearchResponse,
  type Session,
} from '../lib/api';

function responseFromHistory(entry: HistoryEntry): SearchResponse {
  const matching = entry.params.matching;
  return {
    model: entry.params.model,
    function: matching,
    query_tokens: entry.query_terms,
    query_terms: entry.query_terms,
    processed_terms: entry.query_terms,
    unknown_tokens: [],
    truncated: false,
    dropped_terms: [],
    top_k: entry.params.K,
    ranked: matching !== 'and' && matching !== 'or',
    total_matches: entry.results.length,
    results: entry.results,
    message: null,
    response_time_ms: 0,
    p_at_k: entry.p_at_k,
    test_class: entry.test_class ?? null,
    parameters: entry.params,
    history_id: entry.id,
    saved: entry.saved,
    guest: false,
  };
}

export function SearchPage({session, state}: {session: Session | null; state: AppState | null}) {
  const [options, setOptions] = useState<SearchOptions | null>(null);
  const [query, setQuery] = useState('');
  const [testClass, setTestClass] = useState('');
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [relevanceBusy, setRelevanceBusy] = useState(false);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const nextOptions = await api<SearchOptions>('/api/search/options');
        if (!active) return;
        setOptions(nextOptions);
        const historyId = new URLSearchParams(window.location.search).get('history');
        if (historyId) {
          if (!nextOptions.authenticated) {
            setError('Sign in to reopen a stored search.');
          } else {
            const entry = await api<HistoryEntry>(`/api/history/${encodeURIComponent(historyId)}`);
            if (!active) return;
            setResponse(responseFromHistory(entry));
            setQuery(entry.query_raw);
            setTestClass(entry.test_class ?? '');
            setNotice('Reopened stored results. No search was recomputed.');
          }
        }
      } catch (cause) {
        if (active) setError(cause instanceof Error ? cause.message : 'Could not load search options.');
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const selectedParameters = response?.parameters ?? options?.settings;
  const selectedK = selectedParameters
    ? ('K' in selectedParameters ? selectedParameters.K : selectedParameters.k)
    : null;
  const testQueries = options?.test_queries ?? [];
  const testOptions = [
    {value: '', label: 'Free query'},
    ...testQueries.map(item => ({
      value: item.class,
      label: item.class,
      description: item.description,
    })),
  ];

  const runSearch = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      setError('Enter a query before searching.');
      return;
    }
    if (!options?.index_ready) {
      setError('No index is loaded. An administrator must generate it first.');
      return;
    }
    setSearching(true);
    setError('');
    setNotice('');
    try {
      const result = await api<SearchResponse>('/api/search', {
        method: 'POST',
        body: JSON.stringify({query: trimmed, test_class: testClass || null}),
      });
      setResponse(result);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Search failed.');
    } finally {
      setSearching(false);
    }
  };

  const markRelevant = async (newid: number | string, checked: boolean) => {
    if (!response?.history_id || response.test_class) return;
    const nextIds = response.results
      .map(item => String(item.newid) === String(newid) ? checked : item.relevant)
      .map((relevant, index) => relevant ? response.results[index].newid : null)
      .filter((value): value is number | string => value !== null);
    setRelevanceBusy(true);
    setError('');
    try {
      const result = await api<{entry: HistoryEntry}>(`/api/history/${encodeURIComponent(response.history_id)}/relevance`, {
        method: 'PUT',
        body: JSON.stringify({relevant: nextIds}),
      });
      const byId = new Map(result.entry.results.map(item => [String(item.newid), item]));
      setResponse({
        ...response,
        results: response.results.map(item => {
          const updated = byId.get(String(item.newid));
          return updated ? {...item, relevant: updated.relevant} : item;
        }),
        p_at_k: result.entry.p_at_k ?? response.p_at_k,
        saved: result.entry.saved,
      });
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not update relevance.');
    } finally {
      setRelevanceBusy(false);
    }
  };

  const saveSearch = async () => {
    if (!response?.history_id) return;
    setError('');
    try {
      await api(`/api/history/${encodeURIComponent(response.history_id)}/save`, {
        method: 'POST',
        body: '{}',
      });
      setResponse({...response, saved: true});
      setNotice('Saved search.');
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not save the search.');
    }
  };

  const canAct = Boolean(session && response?.history_id);
  const isTest = Boolean(response?.test_class);
  const manageSettings = session?.role === 'admin' ? '/?tab=settings' : null;

  return (
    <VStack gap={5}>
      <VStack gap={1}>
        <Heading level={1}>Search</Heading>
        <Text type="body" color="secondary" className="page-intro">
          Query the Reuters-21578 working corpus. Results show the strongest matches first,
          with highlighted query terms and document classes.
        </Text>
      </VStack>

      {error ? (
        <Banner status="error" title="Search could not complete" description={error} collapsible={false} />
      ) : null}
      {notice ? (
        <Banner status="success" title={notice} collapsible={false} />
      ) : null}
      {!state?.index_ready && !loading ? (
        <Banner
          status="warning"
          title="No index loaded"
          description="An administrator must load the corpus and generate an index before searching."
          collapsible={false}
        />
      ) : null}

      <Card padding={4}>
        <form onSubmit={runSearch}>
          <VStack gap={4}>
            <HStack gap={3} align="end" wrap="wrap">
              <StackItem size="fill">
                <TextInput
                  label="Search terms"
                  type="search"
                  value={query}
                  onChange={setQuery}
                  placeholder="e.g. OPEC oil prices"
                  isRequired
                  hasClear
                  enterKeyHint="search"
                />
              </StackItem>
              {options?.authenticated ? (
                <Selector
                  label="Test query"
                  value={testClass}
                  options={testOptions}
                  onChange={value => {
                    setTestClass(value);
                    if (value) setQuery(value);
                  }}
                  width={260}
                />
              ) : null}
              <Button
                label="Search"
                variant="primary"
                type="submit"
                isLoading={searching}
                isDisabled={!options?.index_ready}
              />
            </HStack>
            <HStack gap={3} align="center" wrap="wrap" justify="between">
              {selectedParameters ? (
                <HStack gap={3} wrap="wrap">
                  <Text type="supporting" color="secondary">Model <Text type="code">{selectedParameters.model}</Text></Text>
                  <Text type="supporting" color="secondary">Matching <Text type="code">{selectedParameters.matching}</Text></Text>
                  <Text type="supporting" color="secondary">K <Text type="code" hasTabularNumbers>{formatInt(selectedK)}</Text></Text>
                  <Text type="supporting" color="secondary">
                    Query limit <Text type="code" hasTabularNumbers>{formatInt(selectedParameters.max_query_terms)}</Text>
                  </Text>
                </HStack>
              ) : null}
              {manageSettings ? (
                <Button
                  label="Manage search settings"
                  variant="ghost"
                  size="sm"
                  href={manageSettings}
                />
              ) : (
                <Text type="supporting" color="secondary">Settings are managed by an administrator.</Text>
              )}
            </HStack>
          </VStack>
        </form>
      </Card>

      <VStack gap={3}>
        <HStack justify="between" align="end" gap={3} wrap="wrap">
          <VStack gap={1}>
            <Heading level={2}>Results</Heading>
            <Text type="supporting" color="secondary">
              {response
                ? `${formatInt(response.total_matches)} matches · ${response.results.length} shown · ${response.response_time_ms} ms`
                : loading ? 'Loading search settings…' : 'No query yet'}
            </Text>
          </VStack>
          <HStack gap={3} align="center" wrap="wrap">
            {response?.p_at_k != null ? (
              <Text type="supporting" color="secondary">P@K {response.p_at_k.toFixed(4)}</Text>
            ) : null}
            {canAct ? (
              <HStack gap={2} wrap="wrap">
                <Button
                  label={response?.saved ? 'Saved' : 'Save search'}
                  variant="secondary"
                  size="sm"
                  isDisabled={Boolean(response?.saved)}
                  onClick={saveSearch}
                />
                <Button
                  label="Download CSV"
                  variant="secondary"
                  size="sm"
                  href={`/api/history/${encodeURIComponent(response!.history_id!)}/download?format=csv`}
                />
                <Button
                  label="Download JSON"
                  variant="secondary"
                  size="sm"
                  href={`/api/history/${encodeURIComponent(response!.history_id!)}/download?format=json`}
                />
              </HStack>
            ) : null}
          </HStack>
        </HStack>

        {response?.unknown_tokens.length ? (
          <Banner
            status="warning"
            title="Ignored terms"
            description={`Not in the vocabulary: ${response.unknown_tokens.join(', ')}`}
            collapsible={false}
          />
        ) : null}
        {response?.truncated ? (
          <Banner
            status="warning"
            title="Query truncated"
            description={`Kept ${response.processed_terms.join(', ')}; dropped ${response.dropped_terms.join(', ')}.`}
            collapsible={false}
          />
        ) : null}

        {!response ? (
          <Card padding={0}>
            <EmptyState
              title={loading ? 'Opening the search workspace' : 'Search the collection'}
              description={loading
                ? 'Loading the active index and search settings.'
                : 'Enter a query above and choose Search to see matching documents.'}
              isCompact
            />
          </Card>
        ) : response.results.length === 0 ? (
          <Card padding={0}>
            <EmptyState
              title="No matching documents"
              description={response.message || 'Try a broader query or a different search setting.'}
              isCompact
            />
          </Card>
        ) : (
          <List edge="flush" listStyle="none">
            {response.results.map(item => {
              const relevant = item.relevant;
              const row = (
                <Item
                  as="li"
                  key={`${item.newid}-${item.rank}`}
                  className={relevant ? 'result-row result-row-relevant' : 'result-row'}
                  label={
                    <VStack gap={1}>
                      <HStack gap={3} justify="between" align="start" wrap="wrap">
                        <HStack gap={2} align="center" wrap="wrap">
                          <VisuallyHidden>Rank </VisuallyHidden>
                          <Text type="label" hasTabularNumbers>{formatInt(item.rank)}</Text>
                          <Heading level={3}>{item.title || '(untitled)'}</Heading>
                        </HStack>
                        <HStack gap={1} align="center">
                          <VisuallyHidden>Score </VisuallyHidden>
                          <Text type="code" hasTabularNumbers>{formatScore(item.score)}</Text>
                        </HStack>
                      </HStack>
                      <HStack gap={2} wrap="wrap">
                        <Text type="label" color="secondary">NEWID</Text>
                        <Text type="code">{String(item.newid)}</Text>
                        <Text type="label" color="secondary">Classes</Text>
                        <Text type="code" color="secondary">{item.classes.length ? item.classes.join(', ') : '—'}</Text>
                      </HStack>
                      <p
                        className="result-snippet"
                        dangerouslySetInnerHTML={{__html: item.snippet_html || item.snippet || ''}}
                      />
                    </VStack>
                  }
                  endContent={
                    canAct && !isTest ? (
                      <CheckboxInput
                        className="result-relevance"
                        label="Relevant"
                        value={relevant}
                        isDisabled={relevanceBusy}
                        onChange={checked => markRelevant(item.newid, checked)}
                      />
                    ) : isTest ? (
                      <Text type="supporting" color={relevant ? 'primary' : 'secondary'}>
                        {relevant ? 'Relevant' : 'Not relevant'}
                      </Text>
                    ) : null
                  }
                />
              );
              return row;
            })}
          </List>
        )}
      </VStack>
    </VStack>
  );
}
