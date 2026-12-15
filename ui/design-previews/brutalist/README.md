# HomeSec brutalist dark preview

Approved visual direction for the HomeSec live-camera screen: dark-only
surfaces, heavy typography, square borders, and signal-red accents.

This folder preserves the isolated, interactive **design preview** that was
approved before integration. The same dark-only visual direction is now applied
to the actual application through `ui/src/styles/brutalist.css`, the shared
tokens, and the application shell. Production continues to use the real
camera/API components, not the sample data in this folder.

## Run locally

From the repository root:

```sh
cd ui
pnpm install --frozen-lockfile
pnpm dev
```

Open `/design-previews/brutalist/` on the Vite development server shown in
the terminal. This entry is available during development; it is not added
to the production UI bundle or application navigation.

## Preview behavior

- Camera filtering, refresh feedback, and technical disclosures use local state.
- Camera data, health indicators, timestamps, and viewports are sample-only.
- Navigation and camera actions display preview-only notices.
- No camera, API, microphone, or storage connections are opened.
- Dark mode is fixed; there is no light-mode toggle.
- Fonts load from Google Fonts, with local generic font fallbacks.
- The layout includes responsive mobile navigation and reduced-motion support.

`Brutalist.tsx` and `_brutalist.css` contain the design. `main.tsx` and
`index.html` provide a standalone entry using the existing UI dependencies.
