import {useState} from 'react';
import {Banner} from '@astryxdesign/core/Banner';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Text, Heading} from '@astryxdesign/core/Text';
import {Link} from '@astryxdesign/core/Link';
import {Tab, TabList} from '@astryxdesign/core/TabList';
import {TextInput} from '@astryxdesign/core/TextInput';
import {VStack} from '@astryxdesign/core/Stack';
import {api, nextPath, type Session} from '../lib/api';

export function AuthPage({mode}: {mode: 'login' | 'register'}) {
  const registering = mode === 'register';
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError('');
    if (registering && password !== confirmation) {
      setError('Passwords do not match.');
      return;
    }
    setSubmitting(true);
    try {
      await api<Session>(registering ? '/api/auth/register' : '/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({username, password}),
      });
      window.location.assign(nextPath());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Authentication failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <VStack gap={5} width="100%" maxWidth={520}>
      <VStack gap={1}>
        <Heading level={1}>{registering ? 'Create account' : 'Sign in'}</Heading>
        <Text type="body" color="secondary">
          {registering
            ? 'Registration creates a standard user account.'
            : 'Sign in to save searches and keep your search history.'}
        </Text>
      </VStack>

      <Card padding={5}>
        <VStack gap={4}>
          <TabList value={mode} onChange={() => {}} hasDivider>
            <Tab value="login" label="Sign in" href="/login" />
            <Tab value="register" label="Create account" href="/register" />
          </TabList>

          <form onSubmit={submit}>
            <VStack gap={4}>
              {error ? (
                <Banner
                  status="error"
                  title={registering ? 'Registration failed' : 'Sign-in failed'}
                  description={error}
                  collapsible={false}
                />
              ) : null}
              <TextInput
                label="Username"
                value={username}
                onChange={setUsername}
                isRequired
                autoComplete="username"
                hasAutoCorrect={false}
                hasSpellCheck={false}
              />
              <TextInput
                label="Password"
                type="password"
                value={password}
                onChange={setPassword}
                isRequired
                autoComplete={registering ? 'new-password' : 'current-password'}
                description={registering ? 'At least 12 characters.' : undefined}
              />
              {registering ? (
                <TextInput
                  label="Confirm password"
                  type="password"
                  value={confirmation}
                  onChange={setConfirmation}
                  isRequired
                  autoComplete="new-password"
                />
              ) : null}
              <Button
                label={registering ? 'Create account' : 'Sign in'}
                variant="primary"
                type="submit"
                isLoading={submitting}
              />
            </VStack>
          </form>

          <Text type="supporting" color="secondary">
            {registering ? 'Already have an account? ' : 'No account? '}
            <Link href={registering ? '/login' : '/register'}>
              {registering ? 'Sign in' : 'Create an account'}
            </Link>
            <br />
            <Link href="/search">Search as a guest</Link> without a history.
          </Text>
        </VStack>
      </Card>
    </VStack>
  );
}
