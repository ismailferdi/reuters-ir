import {defineTheme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral';

/**
 * Soft Lavender palette verification:
 * - Coolors titled this five-colour palette "Soft Lavender":
 *   https://coolors.co/palette/22223b-4a4e69-9a8c98-c9ada7-f2e9e4
 * - The fifth swatch is #F2E9E4 (the source image showed only four hexes).
 *
 * The palette is applied here as Astryx semantic tokens. Components consume
 * token variables only; no component file contains a palette hex.
 */
export const softLavenderTheme = defineTheme({
  name: 'soft-lavender',
  extends: neutralTheme,
  tokens: {
    '--color-background-body': '#F2E9E4',
    '--color-background-surface': '#F2E9E4',
    '--color-background-card': '#F2E9E4',
    '--color-background-popover': '#F2E9E4',
    '--color-background-muted': '#C9ADA7',
    '--color-background-inverted': '#22223B',

    '--color-text-primary': '#22223B',
    '--color-text-secondary': '#4A4E69',
    '--color-text-accent': '#4A4E69',
    '--color-text-disabled': '#9A8C98',
    '--color-icon-primary': '#22223B',
    '--color-icon-secondary': '#4A4E69',
    '--color-icon-accent': '#4A4E69',
    '--color-icon-disabled': '#9A8C98',

    '--color-accent': '#4A4E69',
    '--color-accent-muted': '#4A4E6933',
    '--color-on-accent': '#FFFFFF',
    '--color-neutral': '#C9ADA7',
    '--color-border': '#9A8C98',
    '--color-border-emphasized': '#4A4E69',
    '--color-border-control': '#4A4E69',
    '--color-on-dark': '#F2E9E4',
    '--color-on-light': '#22223B',
    '--focus-outline-color': '#4A4E69',

    '--color-success': '#4A4E69',
    '--color-success-muted': '#C9ADA7',
    '--color-on-success-muted': '#22223B',
    '--color-text-success': '#22223B'
  },
  localTokens: {
    '--color-header-background': '#22223B',
    '--color-header-text': '#F2E9E4',
    '--color-header-muted': '#C9ADA7',
    '--color-header-selected': '#C9ADA7',
    '--color-relevance': '#D4EDDA',
    '--color-relevance-text': '#22223B'
  },
  components: {
    'app-shell-header': {
      base: {backgroundColor: 'var(--color-header-background)'}
    },
    'top-nav': {
      base: {backgroundColor: 'var(--color-header-background)'}
    },
    'top-nav-heading': {
      base: {
        color: 'var(--color-header-text)',
        '--color-text-primary': 'var(--color-header-text)'
      }
    },
    'top-nav-item': {
      base: {color: 'var(--color-header-text)'},
      selected: {
        backgroundColor: 'var(--color-header-selected)',
        color: 'var(--color-text-primary)'
      },
      'mode:drawer': {color: 'var(--color-text-primary)'}
    },
    'progress-bar': {
      base: {'--color-background-muted': 'var(--color-border)'}
    },
    'progress-bar-fill': {
      'variant:neutral': {backgroundColor: 'var(--color-accent)'}
    }
  }
});

export const colorModes = ['light'] as const;
