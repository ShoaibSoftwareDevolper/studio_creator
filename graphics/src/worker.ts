import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { parseContract } from './contracts.js';
import { parseDisplay } from './display.js';
import { bundle } from '@remotion/bundler';
import {
  openBrowser,
  selectComposition,
  renderFrames,
  renderStill,
  renderMedia,
  makeCancelSignal,
} from '@remotion/renderer';

const home = fileURLToPath(new URL('../', import.meta.url));
const path = resolve('bundle');
const started = performance.now();
if (process.argv[2] === 'bundle') {
  await bundle({
    entryPoint: resolve(home, 'dist/composition.js'),
    rootDir: home,
    outDir: path,
    publicDir: null,
    enableCaching: false,
  });
} else {
  const request = parseContract('renderer-request', readFileSync('request.json', 'utf8'));
  const plan = parseDisplay(readFileSync('display.json', 'utf8'), request);
  const inputProps = { plan };
  const { cancelSignal, cancel } = makeCancelSignal();
  process.once('SIGTERM', cancel);
  const opts = request.backend_options as { graphics: string; encoder: string };
  const flags = {
    'no-sandbox': false,
    'disable-setuid-sandbox': false,
    'no-zygote': false,
    'enable-unsafe-swiftshader': false,
    'enable-unsafe-webgpu': false,
    'disable-gpu': true,
    'allow-running-insecure-content': false,
    'disable-site-isolation-trials': false,
    'disable-ipc-flooding-protection': false,
    'ignore-gpu-blocklist': false,
    'disable-client-side-phishing-detection': false,
    'disable-popup-blocking': false,
    'host-resolver-rules': 'MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1',
    'force-color-profile': 'srgb',
  };
  const features = {
    AudioServiceOutOfProcess: true,
    IsolateOrigins: true,
    'site-per-process': true,
    LocalNetworkAccessChecks: true,
    BlockInsecurePrivateNetworkRequests: true,
    PrivateNetworkAccessSendPreflights: true,
    PrivateNetworkAccessRespectPreflightResults: true,
  };
  const browser = await openBrowser('chrome', {
    browserExecutable: '/usr/bin/google-chrome',
    chromeMode: 'chrome-for-testing',
    chromiumOptions: {
      gl: opts.graphics === 'default' ? null : 'angle',
      features,
      flags,
      disableWebSecurity: false,
    },
    logLevel: 'error',
  });
  try {
    const shared = {
      serveUrl: path,
      inputProps,
      puppeteerInstance: browser,
      cancelSignal,
      logLevel: 'error' as const,
      timeoutInMilliseconds: 30000,
    };
    const composition = await selectComposition({ ...shared, id: 'Canonical' });
    const count = plan.frames.length;
    if (
      composition.width !== plan.resolution.width ||
      composition.height !== plan.resolution.height ||
      composition.durationInFrames !== count
    )
      throw Error('Projection mismatch');
    const options = {
      ...shared,
      composition,
      imageFormat: 'png' as const,
      offthreadVideoThreads: 1,
      offthreadVideoCacheSizeInBytes: 33554432,
      mediaCacheSizeInBytes: 33554432,
    };
    mkdirSync('frames');
    if (plan.mode === 'still') {
      await renderStill({ ...options, frame: 0, output: resolve('frames/0.png') });
    } else if (opts.encoder === 'native') {
      await renderMedia({
        ...options,
        codec: 'h264',
        pixelFormat: 'yuv420p',
        colorSpace: 'bt709',
        muted: true,
        concurrency: 1,
        outputLocation: resolve('movie.mp4'),
        overwrite: false,
        crf: 18,
        x264Preset: 'veryfast',
        frameRange: [0, count - 1],
        onProgress: ({ renderedFrames }) => {
          writeFileSync('progress', String(renderedFrames));
        },
      });
    } else {
      await renderFrames({
        ...options,
        concurrency: 1,
        frameRange: [0, count - 1],
        outputDir: null,
        onStart: () => {},
        onFrameBuffer: (buffer, i) => {
          writeFileSync('frames/' + i + '.png', buffer, { flag: 'wx' });
        },
        onFrameUpdate: (n) => {
          writeFileSync('progress', String(n));
        },
      });
    }
    if (opts.encoder !== 'native' && !existsSync('frames/0.png')) throw Error('Missing frame');
    writeFileSync(
      'browser.json',
      JSON.stringify({
        ms: performance.now() - started,
        flags,
        features,
        count,
        fps: composition.fps,
      }),
    );
  } finally {
    await browser.close({ silent: true });
  }
}
