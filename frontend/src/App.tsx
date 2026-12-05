import {useCallback, useEffect, useState} from 'react';
import {api, type AppState, type SearchOptions, type Session, visiblePageTitle} from './lib/api';
import {Shell} from './components/Shell';
import {AuthPage} from './pages/AuthPage';
import {SearchPage} from './pages/SearchPage';
import {AccountPage} from './pages/AccountPage';
import {AdminPage} from './pages/AdminPage';
import {EvaluationPage} from './pages/EvaluationPage';

export default function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [state, setState] = useState<AppState | null>(null);
  const [ready, setReady] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const path = window.location.pathname.replace(/\/+$/, '') || '/';
  const isAuthPage = path === '/login' || path === '/register';

  const refreshState = useCallback(async () => {
    try {
      setState(await api<AppState>('/api/state'));
    } catch {
      setState(null);
    }
  }, []);

  useEffect(() => {
    Promise.all([
      api<SearchOptions>('/api/search/options').catch(() => null),
      api<AppState>('/api/state').catch(() => null),
    ]).then(([options, nextState]) => {
      setSession(options?.authenticated && options.user
        ? {username: options.user, role: options.role}
        : null);
      setState(nextState);
      setReady(true);
    });
  }, []);

  useEffect(() => {
    document.title = `${visiblePageTitle()} — Reuters IR`;
  }, [path]);

  const logout = async () => {
    setSigningOut(true);
    try {
      await api('/api/auth/logout', {
        method: 'POST',
        body: '{}',
      });
    } finally {
      window.location.assign('/login');
    }
  };

  let page;
  if (isAuthPage) {
    page = <AuthPage mode={path === '/register' ? 'register' : 'login'} />;
  } else if (path === '/') {
    page = <AdminPage session={session} state={state} refreshState={refreshState} />;
  } else if (path === '/evaluation') {
    page = <EvaluationPage />;
  } else if (path === '/profile' || path === '/saved') {
    page = <AccountPage mode={path === '/saved' ? 'saved' : 'profile'} />;
  } else {
    page = <SearchPage session={session} state={state} />;
  }

  return (
    <Shell
      session={session}
      state={state}
      isAuthPage={isAuthPage}
      maxWidth={path === '/' ? 1400 : isAuthPage ? 620 : 1280}
      onLogout={logout}
      signingOut={signingOut}
    >
      {ready ? page : <p>Loading…</p>}
    </Shell>
  );
}
