import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['test/**/*.test.ts'],
    // Placement-accuracy tests shell out to ffmpeg, which is slower than a pure
    // unit test but still well under a minute.
    testTimeout: 120_000,
    environment: 'node',
  },
});
