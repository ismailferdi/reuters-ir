import type {ReactNode} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {TopNav, TopNavHeading, TopNavItem} from '@astryxdesign/core/TopNav';
import {MobileNavToggle} from '@astryxdesign/core/MobileNav';
import {Button} from '@astryxdesign/core/Button';
import {Center} from '@astryxdesign/core/Center';
import {HStack} from '@astryxdesign/core/Stack';
import {Text} from '@astryxdesign/core/Text';
import {formatInt, type AppState, type Role} from '../lib/api';

interface NavItem {
  label: string;
  href: string;
  match: string;
}

function currentPath(): string {
  const value = window.location.pathname.replace(/\/+$/, '');
  return value || '/';
}

function Brand({href = '/search'}: {href?: string}) {
  return <TopNavHeading className="app-header-brand" heading="Reuters IR" headingHref={href} />;
}

function AppNavigation({role}: {role: Role}) {
  const path = currentPath();
  const items: NavItem[] = role === 'admin'
    ? [
        {label: 'Search', href: '/search', match: '/search'},
        {label: 'Saved searches', href: '/saved', match: '/saved'},
        {label: 'Profile', href: '/profile', match: '/profile'},
        {label: 'Admin', href: '/', match: '/'},
        {label: 'Evaluation', href: '/evaluation', match: '/evaluation'},
      ]
    : role === 'user'
      ? [
          {label: 'Search', href: '/search', match: '/search'},
          {label: 'Saved searches', href: '/saved', match: '/saved'},
          {label: 'Profile', href: '/profile', match: '/profile'},
        ]
      : [{label: 'Search', href: '/search', match: '/search'}];
  return (
    <>
      {items.map(item => (
        <TopNavItem
          key={item.href}
          className="app-header-nav-item"
          label={item.label}
          href={item.href}
          isSelected={path === item.match}
        />
      ))}
    </>
  );
}

export function Shell({
  children,
  session,
  state,
  isAuthPage = false,
  maxWidth = 1280,
  onLogout,
  signingOut,
}: {
  children: ReactNode;
  session: {username: string; role: Role} | null;
  state: AppState | null;
  isAuthPage?: boolean;
  maxWidth?: number;
  onLogout?: () => void;
  signingOut?: boolean;
}) {
  const status = state?.index_ready
    ? `Index ready · ${state.index_name} · ${formatInt(state.document_count)} docs`
    : state?.index_error
      ? 'Index error'
      : 'No index';
  const topNav = isAuthPage ? (
    <TopNav
      label="Main navigation"
      heading={<Brand href="/search" />}
      endContent={<TopNavItem className="app-header-nav-item" label="Search as guest" href="/search" />}
    />
  ) : !session ? (
    <TopNav
      label="Main navigation"
      heading={<Brand href="/search" />}
      startContent={<AppNavigation role="guest" />}
      endContent={
        <HStack gap={2} align="center" wrap="wrap" hAlign="end">
          <Text type="supporting" className="app-header-status">{status}</Text>
          <TopNavItem className="app-header-nav-item" label="Sign in" href="/login" />
          <TopNavItem className="app-header-nav-item" label="Create account" href="/register" />
        </HStack>
      }
    />
  ) : (
    <TopNav
      label="Main navigation"
      heading={<Brand href="/search" />}
      startContent={<AppNavigation role={session.role} />}
      endContent={
        <HStack gap={2} align="center" wrap="wrap" hAlign="end">
          <Text type="supporting" className="app-header-status">{status}</Text>
          <Text type="supporting" className="app-header-user">{session.username}</Text>
          <Button
            label="Sign out"
            variant="secondary"
            size="sm"
            isLoading={signingOut}
            onClick={onLogout}
          />
          <MobileNavToggle className="app-header-menu-toggle" label="Open navigation" />
        </HStack>
      }
    />
  );

  return (
    <AppShell
      height="auto"
      contentPadding={0}
      variant="surface"
      topNav={topNav}
      mobileNav={{hasToggle: false}}
    >
      <Layout height="auto" padding={4} contentWidth={maxWidth}>
        <LayoutContent isScrollable={false}>
          {!isAuthPage ? (
            <HStack className="app-mobile-status" justify="between" gap={2} wrap="wrap">
              <Text type="supporting" color="secondary">{status}</Text>
              {session ? <Text type="supporting" color="secondary">{session.username}</Text> : null}
            </HStack>
          ) : null}
          {children}
        </LayoutContent>
      </Layout>
    </AppShell>
  );
}

export function AuthFrame({children}: {children: ReactNode}) {
  return (
    <Center axis="both" padding={0}>
      {children}
    </Center>
  );
}
