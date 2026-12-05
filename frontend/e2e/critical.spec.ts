import {expect, test, type Page, type TestInfo} from '@playwright/test';

function uniqueUser(): string {
  return `e2e_${Date.now()}_${Math.floor(Math.random() * 10_000)}`;
}

async function register(page: Page, username: string): Promise<void> {
  await page.goto('/register');
  await page.getByLabel('Username').fill(username);
  await page.getByRole('textbox', {name: 'Password Required', exact: true}).fill('E2ePassword123!');
  await page.getByRole('textbox', {name: 'Confirm password Required', exact: true}).fill('E2ePassword123!');
  await page.locator('form').getByRole('button', {name: 'Create account', exact: true}).click();
  await page.waitForURL('**/search');
}

async function login(page: Page, username: string, password: string): Promise<void> {
  await page.goto('/login');
  await page.getByLabel('Username').fill(username);
  await page.getByLabel('Password').fill(password);
  await page.locator('form').getByRole('button', {name: 'Sign in', exact: true}).click();
  await page.waitForURL('**/search');
}

function watchConsole(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', message => {
    if (message.type() === 'error') errors.push(message.text());
  });
  page.on('pageerror', error => errors.push(String(error)));
  return errors;
}

async function expectNoConsoleErrors(errors: string[], testInfo: TestInfo): Promise<void> {
  await testInfo.attach('console-errors', {body: JSON.stringify(errors), contentType: 'application/json'});
  expect(errors).toEqual([]);
}

async function expectNoPageOverflow(page: Page): Promise<void> {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
}

test('guest can search without an account', async ({page}, testInfo) => {
  const errors = watchConsole(page);
  await page.goto('/search');
  await expect(page.getByRole('heading', {level: 1, name: 'Search'})).toBeVisible();
  await page.getByLabel('Search terms').fill('OPEC oil prices');
  await page.getByRole('button', {name: 'Search', exact: true}).click();
  await expect(page.getByRole('heading', {level: 2, name: 'Results'})).toBeVisible();
  await expect(page.getByText(/matches .* shown .* ms/)).toBeVisible();
  await expect(page.getByRole('link', {name: 'Sign in'})).toBeVisible();
  await expect(page.getByRole('button', {name: 'Save search'})).toHaveCount(0);
  await expectNoPageOverflow(page);
  await expectNoConsoleErrors(errors, testInfo);
});

test('registered user can save, download and reopen a search', async ({page}, testInfo) => {
  const errors = watchConsole(page);
  const username = uniqueUser();
  await register(page, username);
  await expect(page.getByRole('navigation', {name: 'Main navigation'}).getByText(username, {exact: true})).toBeVisible();

  await page.getByLabel('Search terms').fill('oil prices');
  await page.getByRole('button', {name: 'Search', exact: true}).click();
  const firstResult = page.locator('.result-row').first();
  await firstResult.getByRole('checkbox', {name: 'Relevant'}).check();
  await expect(firstResult).toHaveClass(/result-row-relevant/);
  await expect(page.getByRole('button', {name: 'Save search'})).toBeVisible();
  await page.getByRole('button', {name: 'Save search'}).click();
  await expect(page.getByRole('button', {name: 'Saved'})).toBeDisabled();

  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('link', {name: 'Download CSV'}).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/\.csv$/);

  await page.goto('/profile');
  await expect(page.getByRole('heading', {level: 1, name: 'Profile'})).toBeVisible();
  await expect(page.getByText('oil prices', {exact: true}).first()).toBeVisible();
  await expect(page.getByText('Downloads').first()).toBeVisible();

  const reopen = page.getByRole('link', {name: 'Reopen'}).first();
  const reopenHref = await reopen.getAttribute('href');
  await reopen.click();
  await expect(page).toHaveURL(/\/search\?history=/);
  await expect(page.getByRole('searchbox', {name: 'Search terms Required'})).toHaveValue('oil prices');
  expect(reopenHref).toMatch(/^\/search\?history=/);
  await expectNoPageOverflow(page);
  await expectNoConsoleErrors(errors, testInfo);
});

test('mobile navigation and saved pages reflow', async ({page}, testInfo) => {
  const errors = watchConsole(page);
  await page.setViewportSize({width: 360, height: 900});
  const username = uniqueUser();
  await register(page, username);
  await expectNoPageOverflow(page);
  await expect(page.getByRole('heading', {level: 1, name: 'Search'})).toBeVisible();

  await page.getByRole('button', {name: 'Open navigation'}).click();
  await expect(page.getByRole('link', {name: 'Saved searches'})).toBeVisible();
  await expect(page.getByRole('link', {name: 'Profile'})).toBeVisible();
  await page.screenshot({path: 'test-results/mobile-navigation.png'});
  await page.getByRole('link', {name: 'Saved searches'}).click();
  await expect(page.getByRole('heading', {level: 1, name: 'Saved searches'})).toBeVisible();
  await expectNoPageOverflow(page);
  await expectNoConsoleErrors(errors, testInfo);
});

test('admin workbench renders tables and search settings', async ({page}, testInfo) => {
  const username = process.env.E2E_ADMIN_USERNAME;
  const password = process.env.E2E_ADMIN_PASSWORD;
  test.skip(!username || !password, 'Set E2E_ADMIN_USERNAME and E2E_ADMIN_PASSWORD to run the admin check.');
  const errors = watchConsole(page);
  await login(page, username!, password!);
  await page.goto('/');
  await expect(page.getByRole('heading', {level: 1, name: 'Admin'})).toBeVisible();
  await expect(page.getByRole('heading', {level: 2, name: 'Corpus'})).toBeVisible();
  await expect(page.getByRole('heading', {level: 2, name: 'Inspect'})).toBeVisible();
  await expect(page.locator('table').first()).toBeVisible();
  await page.getByRole('tab', {name: 'Settings', exact: true}).click();
  await expect(page.getByRole('combobox', {name: 'Saved index'})).toBeVisible();
  await expect(page.getByLabel('K (results displayed)', {exact: true})).toBeVisible();
  await page.getByRole('link', {name: 'Evaluation'}).click();
  await expect(page.getByRole('heading', {level: 1, name: 'Evaluation'})).toBeVisible();
  await expect(page.getByRole('heading', {level: 2, name: 'Q-nom vs Q-desc'})).toBeVisible();
  await expectNoPageOverflow(page);
  await expectNoConsoleErrors(errors, testInfo);
});
