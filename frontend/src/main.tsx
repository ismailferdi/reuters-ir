import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import {Theme} from '@astryxdesign/core/theme';
import {themes, defaultThemeSlug, themeModes} from './astryx-themes.js';
import App from './App';
import './styles.css';

const root = document.getElementById('root');
if (!root) throw new Error('Missing #root element');

createRoot(root).render(
  <StrictMode>
    <Theme
      theme={themes[defaultThemeSlug]}
      mode={(themeModes[defaultThemeSlug] ?? 'light') as 'light' | 'dark' | 'system'}
    >
      <App />
    </Theme>
  </StrictMode>,
);
