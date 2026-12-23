/* ============================================================================
 * 召喚機関フィッシング・統合WebGPU（WGSL + Three.js WebGPU）エンジン
 * ファイル: NEW_FISHINGMAPS/fishing_webgpu.js
 *
 * 構成:
 *   1. SPOT_ENV_PRESETS (全11マップ × 時間帯 × 季節の事前ベイク環境テーブル)
 *   2. FishingBakeManager (1,536B / Float32Array(384) Uniform + LUT + 2048pxノイズ + 512px地形ベイク)
 *   3. 4段階HDR合成パイプライン:
 *      ① fs_main (WGSL 地形・水面・空・遠景・飛沫 → hdrBgTex rgba16float, .a=solidDist)
 *      ② ThreeUnifiedLayer (単一オフスクリーン THREE.WebGPURenderer 魚群・植生・遮蔽 → u_texThree)
 *      ③ fs_overlay (u_texThree 合成 + SPOT 0 ヘッドライト反射雨雪 + WGSL釣具オーバーレイ → hdrMergedTex)
 *      ④ fs_bloom_x/y + fs_comp (SPOT 8 方式 AgX / 水滴 / 色収差 / 瞳孔適応 / SPOT 7 bShock → swapchain)
 *   4. 全SPOTで樽型歪み0.0（線形ピンホール投影）に統一しThree.jsと1px完全一致
 *   5. 公開API:
 *      window.renderNogaminFishingWebGPU(canvas, params)
 *      window.warmupNogaminFishingWebGPU(canvas, spotIdx)
 *      window.checkNogaminWebGPULandHit(spotIdx, x, z)
 *      window.checkNogaminWebGPUScreenHit(spotIdx, uvX, uvY)
 *      window.disposeNogaminFishingWebGPU()
 *
 * 特別保護:
 *   - SPOT 7 (灼熱マグマ火口湖) は全時間帯で青空化禁止（常に赤黒火山灰空 magmaSky）
 *   - SPOT 7 は強溶岩ブルーム閾値 + 落雷衝撃ブラー bShock を有効化
 *   - SPOT 7 は Three.js HemisphereLight groundColor を 0xff4500 に固定
 * ============================================================================ */
(function setupNogaminUnifiedFishingWebGPU() {
  'use strict';

  var UNIFORM_FLOAT_COUNT = 384;
  var UNIFORM_BYTE_SIZE = UNIFORM_FLOAT_COUNT * 4;
  var NOISE_SIZE = 1024;
  var BAKE_SIZE = 512;
  var LUT_SAMPLES = 32;
  var WARMUP_SPOT_ORDER = new Array(0, 5, 1, 2, 3, 4, 6, 7, 8, 9, 10);

  function clampNum(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }
  function mixNum(a, b, t) {
    return a + (b - a) * t;
  }
  function normalizeVec3(x, y, z) {
    var len = Math.sqrt(x * x + y * y + z * z) || 1.0;
    return new Array(x / len, y / len, z / len);
  }
  function fastHash8(ix, iy) {
    var h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263)) | 0;
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 24) & 255;
  }

  /* ==========================================================================
   * 1. 全11SPOT 環境・カメラ・ライティング事前ベイクプリセット
   * ========================================================================== */
  var SPOT_ENV_PRESETS = new Array(
    {
      id: 0, name: '防波堤・テトラ帯', isOcean: true, isLake: false, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 4.08, 1.82), stanceScale: 0.85, camYScale: 0.50,
      basePitch: -0.35, fovScale: 0.68, yawScale: 0.45,
      deepWater: new Array(0.002, 0.018, 0.052), sssCol: new Array(0.008, 0.135, 0.195),
      waterLevelY: -0.18, absorb: new Array(0.45, 0.15, 0.10),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.32, satBase: 1.32, expoBase: 1.18, lensWetGain: 0.90,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x8ecae6, hemiGround: 0x0a364d, hemiInt: 2.3,
      sunHex: 0xfff4e0, sunInt: 3.4, useThreeLayer: false, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-24.0, 24.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'カタクチイワシ群', countMin: 36, countMax: 58, len: 0.20, thick: 0.82, depthMin: 0.35, depthMax: 0.95, speed: 1.45, tint: 0x4b93b0, flashRate: 0.35 },
        { name: 'イナッコ・サバ群', countMin: 20, countMax: 34, len: 0.31, thick: 0.96, depthMin: 0.55, depthMax: 1.25, speed: 1.22, tint: 0x3f849e, flashRate: 0.26 },
        { name: 'マアジ中層群', countMin: 14, countMax: 24, len: 0.26, thick: 1.08, depthMin: 0.85, depthMax: 1.65, speed: 0.88, tint: 0x357288, flashRate: 0.20 },
        { name: 'クロダイ・メジナ群', countMin: 6, countMax: 11, len: 0.40, thick: 1.32, depthMin: 1.25, depthMax: 2.15, speed: 0.54, tint: 0x2b5c6e, flashRate: 0.12 }
      )
    },
    {
      id: 1, name: '荒磯・黒潮', isOcean: true, isLake: false, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 3.85, 0.40), stanceScale: 0.5525, camYScale: 0.42,
      basePitch: -0.34, fovScale: 0.72, yawScale: 0.45,
      deepWater: new Array(0.002, 0.022, 0.068), sssCol: new Array(0.010, 0.165, 0.220),
      waterLevelY: -0.20, absorb: new Array(0.42, 0.14, 0.09),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.30, satBase: 1.26, expoBase: 1.20, lensWetGain: 1.05,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x90d5ff, hemiGround: 0x072c44, hemiInt: 2.4,
      sunHex: 0xfff5e4, sunInt: 3.6, useThreeLayer: false, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-28.0, 28.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'キビナゴ群', countMin: 36, countMax: 56, len: 0.18, thick: 0.72, depthMin: 0.30, depthMax: 0.85, speed: 1.65, tint: 0x5ca8c8, flashRate: 0.42 },
        { name: 'イスズミ・メジナ群', countMin: 12, countMax: 22, len: 0.36, thick: 1.28, depthMin: 0.70, depthMax: 1.60, speed: 0.85, tint: 0x2f6072, flashRate: 0.16 },
        { name: 'イサキ中層群', countMin: 14, countMax: 24, len: 0.30, thick: 1.02, depthMin: 0.90, depthMax: 1.90, speed: 1.02, tint: 0x3b7c96, flashRate: 0.22 },
        { name: 'カンパチ・ヒラマサ', countMin: 4, countMax: 8, len: 0.56, thick: 1.15, depthMin: 1.10, depthMax: 2.40, speed: 1.40, tint: 0x2a6680, flashRate: 0.28 }
      )
    },
    {
      id: 2, name: '外洋沖磯・神子元島', isOcean: true, isLake: false, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 4.10, 0.20), stanceScale: 0.5525, camYScale: 0.45,
      basePitch: -0.32, fovScale: 0.70, yawScale: 0.45,
      deepWater: new Array(0.001, 0.015, 0.058), sssCol: new Array(0.008, 0.145, 0.240),
      waterLevelY: -0.22, absorb: new Array(0.38, 0.13, 0.08),
      bloomThresh: 1.90, bloomGainDay: 0.15, bloomGainNight: 0.32, satBase: 1.26, expoBase: 1.20, lensWetGain: 1.08,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x8cc8f2, hemiGround: 0x06253c, hemiInt: 2.3,
      sunHex: 0xfff6e8, sunInt: 3.7, useThreeLayer: false, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-32.0, 32.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'タカベ群', countMin: 30, countMax: 48, len: 0.22, thick: 0.90, depthMin: 0.35, depthMax: 1.05, speed: 1.48, tint: 0x4b99b8, flashRate: 0.34 },
        { name: '尾長メジナ群', countMin: 10, countMax: 18, len: 0.42, thick: 1.26, depthMin: 0.80, depthMax: 1.85, speed: 0.92, tint: 0x2d647a, flashRate: 0.18 },
        { name: 'イシダイ群', countMin: 4, countMax: 8, len: 0.46, thick: 1.42, depthMin: 1.15, depthMax: 2.30, speed: 0.68, tint: 0x2a5464, flashRate: 0.14 },
        { name: 'モロコ・クエ', countMin: 2, countMax: 4, len: 0.72, thick: 1.52, depthMin: 1.80, depthMax: 2.85, speed: 0.48, tint: 0x22414d, flashRate: 0.08 }
      )
    },
    {
      id: 3, name: '沖合トローリング', isOcean: true, isLake: false, isMagma: false, isOffshore: true,
      camPos: new Array(0.0, 2.38, 0.0), stanceScale: 0.4675, camYScale: 0.35,
      basePitch: -0.22, fovScale: 0.68, yawScale: 0.45,
      deepWater: new Array(0.001, 0.012, 0.048), sssCol: new Array(0.006, 0.125, 0.235),
      waterLevelY: -0.25, absorb: new Array(0.32, 0.11, 0.07),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.28, satBase: 1.28, expoBase: 1.20, lensWetGain: 1.15,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x86c6f8, hemiGround: 0x05203a, hemiInt: 2.3,
      sunHex: 0xfff8eb, sunInt: 3.8, useThreeLayer: false, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-40.0, 40.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'トビウオ群', countMin: 18, countMax: 30, len: 0.30, thick: 0.80, depthMin: 0.22, depthMax: 0.75, speed: 2.25, tint: 0x5aa6cc, flashRate: 0.45 },
        { name: 'カツオ群', countMin: 12, countMax: 22, len: 0.46, thick: 1.08, depthMin: 0.55, depthMax: 1.45, speed: 2.10, tint: 0x2e6e94, flashRate: 0.32 },
        { name: 'シイラ群', countMin: 6, countMax: 12, len: 0.68, thick: 1.02, depthMin: 0.40, depthMax: 1.35, speed: 1.88, tint: 0x3b8ea6, flashRate: 0.30 },
        { name: 'キハダマグロ群', countMin: 4, countMax: 8, len: 0.92, thick: 1.24, depthMin: 1.10, depthMax: 2.40, speed: 1.95, tint: 0x1e4d70, flashRate: 0.20 }
      )
    },
    {
      id: 4, name: '深海岬・断崖', isOcean: true, isLake: false, isMagma: false, isOffshore: false,
      camPos: new Array(-0.35, 3.65, 16.2), stanceScale: 0.5525, camYScale: 0.55,
      basePitch: -0.18, fovScale: 0.68, yawScale: 0.45,
      deepWater: new Array(0.0002, 0.009, 0.028), sssCol: new Array(0.002, 0.072, 0.115),
      waterLevelY: -0.15, absorb: new Array(0.58, 0.18, 0.09),
      bloomThresh: 1.95, bloomGainDay: 0.20, bloomGainNight: 0.36, satBase: 1.50, expoBase: 1.48, lensWetGain: 1.05,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x82b4dc, hemiGround: 0x051a2e, hemiInt: 2.2,
      sunHex: 0xfff0dc, sunInt: 3.5, useThreeLayer: true, useEZTree: true, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-32.0, 32.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'ムツ中層群', countMin: 16, countMax: 28, len: 0.28, thick: 1.04, depthMin: 0.90, depthMax: 1.85, speed: 1.05, tint: 0x326b88, flashRate: 0.22 },
        { name: 'ブリ・ワラサ群', countMin: 8, countMax: 14, len: 0.58, thick: 1.12, depthMin: 0.80, depthMax: 2.00, speed: 1.52, tint: 0x285c78, flashRate: 0.28 },
        { name: 'マダイ深場群', countMin: 5, countMax: 10, len: 0.48, thick: 1.32, depthMin: 1.30, depthMax: 2.50, speed: 0.72, tint: 0x6b4f58, flashRate: 0.16 },
        { name: 'アカハタ・深海根魚', countMin: 4, countMax: 8, len: 0.40, thick: 1.26, depthMin: 1.50, depthMax: 2.75, speed: 0.50, tint: 0x5c363e, flashRate: 0.12 }
      )
    },
    {
      id: 5, name: '渓流・清流池', isOcean: false, isLake: true, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 2.55, 4.80), stanceScale: 1.19, camYScale: 0.40,
      basePitch: -0.30, fovScale: 0.72, yawScale: 0.45,
      deepWater: new Array(0.012, 0.068, 0.062), sssCol: new Array(0.048, 0.185, 0.145),
      waterLevelY: 0.0, absorb: new Array(0.58, 0.32, 0.28),
      bloomThresh: 1.95, bloomGainDay: 0.13, bloomGainNight: 0.26, satBase: 1.24, expoBase: 1.20, lensWetGain: 0.65,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0xb2e2c8, hemiGround: 0x163222, hemiInt: 2.4,
      sunHex: 0xfff5dc, sunInt: 3.3, useThreeLayer: true, useEZTree: true, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-18.0, 18.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'オイカワ・カワムツ群', countMin: 24, countMax: 38, len: 0.17, thick: 0.92, depthMin: 0.18, depthMax: 0.55, speed: 0.78, tint: 0x88b498, flashRate: 0.34 },
        { name: 'ヘラブナ・マブナ群', countMin: 10, countMax: 18, len: 0.32, thick: 1.34, depthMin: 0.35, depthMax: 0.85, speed: 0.68, tint: 0x7c8a56, flashRate: 0.28 },
        { name: 'ニシキゴイ・マゴイ群', countMin: 4, countMax: 7, len: 0.58, thick: 1.24, depthMin: 0.28, depthMax: 0.88, speed: 0.62, tint: 0xc85432, flashRate: 0.22 },
        { name: 'ナマズ・大ゴイ影', countMin: 1, countMax: 2, len: 0.78, thick: 1.15, depthMin: 0.75, depthMax: 1.25, speed: 0.36, tint: 0x3a3628, flashRate: 0.08 }
      )
    },
    {
      id: 6, name: '黄金バナナ湖', isOcean: false, isLake: true, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 3.80, 0.0), stanceScale: 0.85, camYScale: 0.50,
      basePitch: -0.22, fovScale: 0.70, yawScale: 0.45,
      deepWater: new Array(0.045, 0.145, 0.095), sssCol: new Array(0.060, 0.240, 0.200),
      waterLevelY: 0.0, absorb: new Array(0.42, 0.30, 0.72),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.32, satBase: 1.32, expoBase: 1.36, lensWetGain: 1.0,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0xa2d4dc, hemiGround: 0x162d30, hemiInt: 2.3,
      sunHex: 0xfff0d4, sunInt: 3.3, useThreeLayer: false, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-26.0, 26.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'ワカサギ群', countMin: 28, countMax: 46, len: 0.14, thick: 0.70, depthMin: 0.28, depthMax: 0.85, speed: 1.18, tint: 0x5c8fa0, flashRate: 0.34 },
        { name: 'ウグイ・オイカワ群', countMin: 16, countMax: 28, len: 0.20, thick: 0.82, depthMin: 0.35, depthMax: 1.00, speed: 1.02, tint: 0x477784, flashRate: 0.24 },
        { name: 'ヒメマス群', countMin: 8, countMax: 15, len: 0.30, thick: 0.94, depthMin: 0.65, depthMax: 1.45, speed: 1.12, tint: 0x3b6e82, flashRate: 0.20 },
        { name: 'コイ・フナ大型', countMin: 4, countMax: 8, len: 0.50, thick: 1.32, depthMin: 0.80, depthMax: 1.75, speed: 0.52, tint: 0x424a3e, flashRate: 0.10 }
      )
    },
    {
      id: 7, name: '灼熱マグマ火口湖', isOcean: false, isLake: true, isMagma: true, isOffshore: false,
      camPos: new Array(0.0, 3.80, -2.60), stanceScale: 0.85, camYScale: 0.45,
      basePitch: -0.22, fovScale: 0.70, yawScale: 0.45,
      deepWater: new Array(0.16, 0.02, 0.006), sssCol: new Array(1.25, 0.36, 0.04),
      waterLevelY: 0.0, absorb: new Array(0.18, 0.85, 1.35),
      bloomThresh: 1.28, bloomGainDay: 0.46, bloomGainNight: 0.62, satBase: 1.42, expoBase: 1.26, lensWetGain: 0.0,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x6b1d0c, hemiGround: 0xff4500, hemiInt: 2.8,
      sunHex: 0xff6a1a, sunInt: 3.4, useThreeLayer: true, useEZTree: false, hasEmbers: true, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-28.0, 28.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: '火種グッピー群', countMin: 20, countMax: 34, len: 0.22, thick: 0.88, depthMin: 0.25, depthMax: 0.70, speed: 1.35, tint: 0xff7b1c, flashRate: 0.40 },
        { name: 'マグマウナギ群', countMin: 10, countMax: 18, len: 0.42, thick: 0.68, depthMin: 0.35, depthMax: 0.95, speed: 1.05, tint: 0xff4500, flashRate: 0.28 },
        { name: '紅蓮ナマズ群', countMin: 5, countMax: 10, len: 0.54, thick: 1.26, depthMin: 0.50, depthMax: 1.30, speed: 0.68, tint: 0xd9380b, flashRate: 0.16 },
        { name: '溶岩竜魚', countMin: 2, countMax: 5, len: 0.82, thick: 1.38, depthMin: 0.70, depthMax: 1.65, speed: 0.85, tint: 0xffaa22, flashRate: 0.32 }
      )
    },
    {
      id: 8, name: '秘境渓谷・深淵急流', isOcean: false, isLake: true, isMagma: false, isOffshore: false,
      camPos: new Array(4.6, 2.55, 5.6), stanceScale: 1.19, camYScale: 0.40,
      basePitch: -0.30, fovScale: 0.88, yawScale: 0.45,
      deepWater: new Array(0.015, 0.028, 0.095), sssCol: new Array(0.048, 0.145, 0.240),
      waterLevelY: 0.0, absorb: new Array(0.55, 0.34, 0.22),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.32, satBase: 1.28, expoBase: 1.26, lensWetGain: 0.95,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: -0.32,
      hemiSky: 0x9ecae8, hemiGround: 0x162b38, hemiInt: 2.3,
      sunHex: 0xfff3dc, sunInt: 3.4, useThreeLayer: true, useEZTree: true, hasEmbers: false, hasSpray: true, hasGulls: false,
      shoreRange: new Array(-20.0, 20.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'アマゴ群', countMin: 18, countMax: 30, len: 0.24, thick: 0.88, depthMin: 0.25, depthMax: 0.75, speed: 1.38, tint: 0x4280a4, flashRate: 0.28 },
        { name: 'サツキマス群', countMin: 10, countMax: 16, len: 0.34, thick: 0.98, depthMin: 0.45, depthMax: 1.10, speed: 1.48, tint: 0x3b769a, flashRate: 0.26 },
        { name: '深淵イワナ群', countMin: 6, countMax: 12, len: 0.38, thick: 1.04, depthMin: 0.65, depthMax: 1.45, speed: 0.95, tint: 0x2d5874, flashRate: 0.16 },
        { name: '大淵ニジマス・イトウ', countMin: 3, countMax: 6, len: 0.62, thick: 1.16, depthMin: 0.85, depthMax: 1.75, speed: 0.82, tint: 0x24465e, flashRate: 0.14 }
      )
    },
    {
      id: 9, name: '遠浅サーフ・砂浜', isOcean: true, isLake: false, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 2.85, 0.20), stanceScale: 0.85, camYScale: 0.40,
      basePitch: -0.24, fovScale: 0.72, yawScale: 0.45,
      deepWater: new Array(0.004, 0.036, 0.072), sssCol: new Array(0.024, 0.205, 0.225),
      waterLevelY: -0.15, absorb: new Array(0.46, 0.18, 0.13),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.28, satBase: 1.24, expoBase: 1.20, lensWetGain: 0.95,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0x9ad4f4, hemiGround: 0x1a3842, hemiInt: 2.4,
      sunHex: 0xfff7e6, sunInt: 3.6, useThreeLayer: true, useEZTree: false, hasEmbers: false, hasSpray: false, hasGulls: true,
      shoreRange: new Array(-35.0, 35.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'カタクチ・ベイト群', countMin: 34, countMax: 54, len: 0.18, thick: 0.78, depthMin: 0.28, depthMax: 0.80, speed: 1.62, tint: 0x5ca4b8, flashRate: 0.40 },
        { name: 'シロギス群', countMin: 16, countMax: 28, len: 0.24, thick: 0.84, depthMin: 0.42, depthMax: 1.05, speed: 1.02, tint: 0x769aa0, flashRate: 0.22 },
        { name: 'ヒラメ・マゴチ', countMin: 4, countMax: 8, len: 0.52, thick: 1.48, depthMin: 0.75, depthMax: 1.45, speed: 0.56, tint: 0x5c5848, flashRate: 0.10 },
        { name: 'シーバス・青物', countMin: 5, countMax: 10, len: 0.64, thick: 1.06, depthMin: 0.55, depthMax: 1.45, speed: 1.58, tint: 0x3a6e82, flashRate: 0.30 }
      )
    },
    {
      id: 10, name: '高原カルデラ湖・砂浜', isOcean: false, isLake: true, isMagma: false, isOffshore: false,
      camPos: new Array(0.0, 2.75, 0.20), stanceScale: 0.85, camYScale: 0.42,
      basePitch: -0.22, fovScale: 0.74, yawScale: 0.45,
      deepWater: new Array(0.004, 0.032, 0.068), sssCol: new Array(0.022, 0.185, 0.215),
      waterLevelY: 0.0, absorb: new Array(0.48, 0.22, 0.16),
      bloomThresh: 1.95, bloomGainDay: 0.14, bloomGainNight: 0.28, satBase: 1.24, expoBase: 1.20, lensWetGain: 0.72,
      threeCamOff: new Array(0.0, 0.0, 0.0), threeYawOff: 0.0,
      hemiSky: 0xa4d8f2, hemiGround: 0x16323c, hemiInt: 2.4,
      sunHex: 0xfff8e6, sunInt: 3.5, useThreeLayer: true, useEZTree: true, hasEmbers: false, hasSpray: false, hasGulls: false,
      shoreRange: new Array(-35.0, 35.0), ridgeAzRange: new Array(-1.57, 1.57),
      species: new Array(
        { name: 'ワカサギ表層群', countMin: 30, countMax: 48, len: 0.15, thick: 0.72, depthMin: 0.25, depthMax: 0.78, speed: 1.25, tint: 0x6298ac, flashRate: 0.34 },
        { name: 'ブラックバス群', countMin: 8, countMax: 14, len: 0.40, thick: 1.18, depthMin: 0.45, depthMax: 1.25, speed: 1.05, tint: 0x3b5c48, flashRate: 0.18 },
        { name: 'サクラマス群', countMin: 6, countMax: 12, len: 0.46, thick: 1.04, depthMin: 0.65, depthMax: 1.55, speed: 1.38, tint: 0x427c92, flashRate: 0.26 },
        { name: 'レイクトラウト大型', countMin: 3, countMax: 6, len: 0.68, thick: 1.16, depthMin: 1.05, depthMax: 2.10, speed: 0.88, tint: 0x2e5862, flashRate: 0.14 }
      )
    }
  );

  function getPreset(spotIdx) {
    var idx = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
    return SPOT_ENV_PRESETS.at(idx);
  }

  /* ==========================================================================
   * 2. 公開API: JS事前ベイク一致 着水陸地判定
   * ========================================================================== */
  function evalShorelineZJS(spotIdx, x) {
    var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
    if (sk === 0) return 4.4;
    if (sk === 1) return 3.6 + Math.sin(x * 0.24) * 1.1 + Math.cos(x * 0.11 + 0.7) * 0.6;
    if (sk === 2) return 3.2 + Math.sin(x * 0.20 + 0.3) * 0.9;
    if (sk === 3) return -12.0;
    if (sk === 4) return 4.2 + Math.sin(x * 0.18 - 0.5) * 1.4;
    if (sk === 5) return 3.8 + Math.sin(x * 0.28) * 0.9;
    if (sk === 6) return 4.0 + Math.cos(x * 0.22) * 0.8;
    if (sk === 7) return 3.4 + Math.sin(x * 0.26) * 1.0;
    if (sk === 8) return 2.8 + Math.sin(x * 0.18) * 0.6;
    if (sk === 9) return 14.2 + Math.sin(x * 0.14 + 0.4) * 0.55;
    if (sk === 10) return 11.8 + Math.sin(x * 0.12 + 0.5) * 0.85;
    return 4.0;
  }

  function evalRidgeHeightJS(spotIdx, azRad) {
    var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
    var u = azRad * 2.6 + 1.0;
    var r1 = 0.5 + 0.28 * Math.sin(u * 1.9 + 0.4) + 0.14 * Math.cos(u * 3.7 - 0.8);
    var r2 = 0.5 + 0.26 * Math.sin(u * 2.4 - 0.6) + 0.16 * Math.sin(u * 4.9 + 1.2);
    if (sk === 0) {
      var fade = clampNum((azRad + 0.55) / 0.35, 0.0, 1.0) * (1.0 - clampNum((azRad - 1.15) / 0.45, 0.0, 1.0));
      return new Array((0.015 + r1 * 0.040) * fade, (0.009 + r2 * 0.028) * fade);
    }
    if (sk === 7) return new Array(0.08 + r1 * 0.18, 0.05 + r2 * 0.14);
    if (sk === 10) return new Array(0.05 + r1 * 0.14, 0.03 + r2 * 0.10);
    if (sk === 5 || sk === 6 || sk === 8) return new Array(0.09 + r1 * 0.16, 0.06 + r2 * 0.12);
    return new Array(0.01 + r1 * 0.035, 0.008 + r2 * 0.024);
  }

  window.checkNogaminWebGPULandHit = function(spotIdx, x, z) {
    var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
    var wx = Number(x) || 0.0;
    var wz = Number(z) || 0.0;
    if (sk === 3) return false;
    if (sk === 0) {
      if (wz < 4.55) return true;
      if (wz < 8.45) {
        var tetraWave = Math.sin(wx * 3.02 + 0.5) * 0.45 + Math.cos(wx * 1.41) * 0.25;
        return wz < (5.75 + tetraWave);
      }
      return false;
    }
    if (sk === 8) {
      var centerX = -0.8 + Math.sin(wz * 0.08) * 1.6;
      return Math.abs(wx - centerX) > 6.8;
    }
    if (sk === 6) {
      if (Math.abs(wx) < 1.35 && wz < 8.2) return true;
    }
    if (sk === 5) {
      var cove5 = Math.exp(-Math.pow((wx + 3.8) * 0.35, 2.0)) * -1.4 + Math.exp(-Math.pow((wx - 4.2) * 0.32, 2.0)) * -1.1;
      var sz5 = 7.6 + Math.sin(wx * 0.24 + 0.4) * 0.38 + Math.cos(wx * 0.52) * 0.16 + cove5;
      var cape5 = Math.exp(-Math.pow((wx - 5.5) * 0.16, 2.0)) * -6.5 + Math.exp(-Math.pow((wx + 8.5) * 0.14, 2.0)) * -4.8;
      var fz5 = 52.0 - (wx * wx) * 0.022 + Math.sin(wx * 0.11 + 0.6) * 2.8 + cape5;
      return (wz < sz5 + 0.15) || (wz > fz5 - 0.35);
    }
    if (sk === 7) {
      var islandD = Math.sqrt((wx - 5.2) * (wx - 5.2) + (wz - 14.5) * (wz - 14.5));
      if (islandD < 2.6) return true;
    }
    return wz < evalShorelineZJS(sk, wx);
  };

  /* ==========================================================================
   * 3. FishingBakeManager (1,536B Uniform + LUT + 2048pxノイズ + 512pxベイク)
   * ========================================================================== */
  var bakeMgr = {
    uData: new Float32Array(UNIFORM_FLOAT_COUNT),
    noiseBytes: null,
    bakeCache: new Map(),
    shoreLutCache: new Map(),
    ridgeLutCache: new Map(),

    getNoiseBytes: function() {
      if (this.noiseBytes) return this.noiseBytes;
      if (window._nogaminSharedNoiseBytes1024 && window._nogaminSharedNoiseBytes1024.length === NOISE_SIZE * NOISE_SIZE * 4) {
        this.noiseBytes = window._nogaminSharedNoiseBytes1024;
        return this.noiseBytes;
      }
      var nBytes = new Uint8Array(NOISE_SIZE * NOISE_SIZE * 4);
      var y = 0;
      var x = 0;
      var idx = 0;
      for (y = 0; y < NOISE_SIZE; y++) {
        for (x = 0; x < NOISE_SIZE; x++) {
          idx = (y * NOISE_SIZE + x) * 4;
          nBytes[idx] = fastHash8(x, y);
          nBytes[idx + 1] = fastHash8((x + 731) & 1023, (y + 1297) & 1023);
          nBytes[idx + 2] = fastHash8((x + 1543) & 1023, (y + 419) & 1023);
          nBytes[idx + 3] = 255;
        }
      }
      this.noiseBytes = nBytes;
      window._nogaminSharedNoiseBytes1024 = nBytes;
      return nBytes;
    },

    getSpotBakeBytes: function(spotIdx) {
      var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
      if (this.bakeCache.has(sk)) return this.bakeCache.get(sk);
      var bytes = new Uint8Array(BAKE_SIZE * BAKE_SIZE * 4);
      var by = 0;
      var bx = 0;
      var idx = 0;
      if (sk === 5) {
        // SPOT 5 池底(16bit: R,G)・手前岸Z(B)・対岸Z(A) を 512x512 RGBA8 へ事前ベイク
        // 原本2048pxノイズ格子をハッシュから直接復元 (GPUのバイリニア補間と同一)
        var nTex = function(ix, iy, ch) {
          return ch === 1 ? fastHash8((ix + 731) & 2047, (iy + 1297) & 2047) : fastHash8(ix & 2047, iy & 2047);
        };
        var nSample = function(x, y, ch) {
          var ix = Math.floor(x); var iy = Math.floor(y);
          var fx = x - ix; var fy = y - iy;
          var top = mixNum(nTex(ix, iy, ch), nTex(ix + 1, iy, ch), fx);
          var btm = mixNum(nTex(ix, iy + 1, ch), nTex(ix + 1, iy + 1, ch), fx);
          return mixNum(top, btm, fy) / 255.0;
        };
        var rdg = function(v) { var r = 1.0 - Math.abs(v * 2.0 - 1.0); return r * r; };
        var fbmJ = function(x, y) {
          var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
          return 0.5 * nSample(x, y, 0) + 0.25 * nSample(x2, y2, 0) + 0.125 * nSample(x, y, 1) + 0.0625 * nSample(1.6 * x2 - 1.2 * y2, 1.2 * x2 + 1.6 * y2, 0);
        };
        var ridJ = function(x, y) {
          var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
          return 0.48 * rdg(nSample(x, y, 0)) + 0.26 * rdg(nSample(x2 * 1.1, y2 * 1.1, 0)) + 0.16 * rdg(nSample(x, y, 1)) + 0.10 * rdg(nSample((1.6 * x2 - 1.2 * y2) * 1.15, (1.2 * x2 + 1.6 * y2) * 1.15, 0));
        };
        var sStep = function(e0, e1, v) {
          var t = clampNum((v - e0) / (e1 - e0), 0.0, 1.0);
          return t * t * (3.0 - 2.0 * t);
        };
        var shoreZ5 = function(x) {
          var cove = Math.exp(-Math.pow((x + 3.8) * 0.35, 2.0)) * -1.4 + Math.exp(-Math.pow((x - 4.2) * 0.32, 2.0)) * -1.1;
          return 7.6 + Math.sin(x * 0.24 + 0.4) * 0.38 + Math.cos(x * 0.52) * 0.16 + cove;
        };
        var farZ5 = function(x) {
          var cape = Math.exp(-Math.pow((x - 5.5) * 0.16, 2.0)) * -6.5 + Math.exp(-Math.pow((x + 8.5) * 0.14, 2.0)) * -4.8;
          return 52.0 - (x * x) * 0.022 + Math.sin(x * 0.11 + 0.6) * 2.8 + cape;
        };
        for (bx = 0; bx < BAKE_SIZE; bx++) {
          var wx5 = -60.0 + (bx / (BAKE_SIZE - 1)) * 120.0;
          var sz5 = shoreZ5(wx5);
          var fz5 = farZ5(wx5);
          var bByte = clampNum(Math.round(((sz5 - 4.0) / 8.0) * 255.0), 0, 255);
          var aByte = clampNum(Math.round(((fz5 - 10.0) / 50.0) * 255.0), 0, 255);
          for (by = 0; by < BAKE_SIZE; by++) {
            var v5 = by / (BAKE_SIZE - 1);
            var wz5 = v5 * v5 * 580.0;
            var n1 = fbmJ(wx5 * 0.24 + 1.7, wz5 * 0.24 + 3.1);
            var n2 = ridJ(wx5 * 0.58 - 2.4, wz5 * 0.58 - 1.8);
            var n3 = fbmJ(wx5 * 0.065 + 4.2, wz5 * 0.065 + 1.3);
            var grassEdge = sStep(sz5 + 0.55, sz5 - 0.30, wz5) * (0.22 + n1 * 0.14);
            var bankSlope = sStep(sz5 - 0.30, sz5 - 1.80, wz5) * (0.42 + n2 * 0.16);
            var centerClear = 1.0 - Math.exp(-Math.pow((wx5 + 1.6) / 7.5, 2.0)) * 0.42;
            var farBank = sStep(fz5 - 1.6, fz5 + 3.4, wz5) * (1.85 + n2 * 1.25) * centerClear;
            var midTerrace = sStep(fz5 + 4.5, fz5 + 22.0, wz5) * (2.6 + n1 * 2.1);
            var valleyV = sStep(4.0, 56.0, Math.abs(wx5 + Math.sin(wz5 * 0.008) * 12.0));
            var ridgeMacro = fbmJ(wx5 * 0.0065 + 2.1, wz5 * 0.0065 + 1.4);
            var ridgeDetail = ridJ(wx5 * 0.018 - 1.3, wz5 * 0.018 - 2.8);
            var nearMtn = sStep(fz5 + 14.0, fz5 + 135.0, wz5) * ((3.6 + valleyV * 10.5) + ridgeDetail * 6.2 + n3 * 2.6);
            var midMtn = sStep(130.0, 330.0, wz5) * (11.5 + valleyV * 18.5 + ridgeMacro * 15.5 + ridgeDetail * 5.0);
            var farMtn = sStep(280.0, 560.0, wz5) * (20.5 + fbmJ(wx5 * 0.0040 - 2.1, wz5 * 0.0040 - 4.7) * 27.0 + ridgeMacro * 8.8);
            var sideWing = sStep(18.5, 34.0, Math.abs(wx5)) * sStep(sz5, fz5 + 24.0, wz5) * (3.2 + n1 * 2.0);
            var edgeDist = Math.min(Math.max(0.0, wz5 - sz5), Math.max(0.0, fz5 - wz5));
            var basin = -sStep(0.0, 7.2, edgeDist) * (1.75 + n1 * 0.35);
            var shoreTerrace = sStep(32.5, 36.5, wz5) * (1.18 + n1 * 0.22);
            var rawBed = basin + grassEdge + bankSlope + shoreTerrace + farBank * 0.42 + midTerrace * 0.85 + nearMtn + midMtn + farMtn + sideWing;
            var vistaCorr = sStep(16.5, 11.5, Math.abs(wx5)) * sStep(12.0, 22.0, wz5) * sStep(35.0, 31.5, wz5);
            rawBed = mixNum(rawBed, Math.min(rawBed, -0.35), vistaCorr);
            var houseBench = sStep(18.5, 12.5, Math.abs(wx5)) * sStep(34.2, 36.8, wz5) * sStep(46.5, 43.0, wz5);
            rawBed = mixNum(rawBed, 1.15 + n1 * 0.08, houseBench * 0.92);
            var q16 = clampNum(Math.round(((rawBed + 3.0) / 120.0) * 65535.0), 0, 65535);
            idx = (by * BAKE_SIZE + bx) * 4;
            bytes[idx] = (q16 >> 8) & 255;
            bytes[idx + 1] = q16 & 255;
            bytes[idx + 2] = bByte;
            bytes[idx + 3] = aByte;
          }
        }
      } else if (sk === 8) {
        // SPOT 8 川底(16bit: R,G)・流心中心線 abyssCenterX(16bit: B,A) を 512x512 RGBA8 へ事前ベイク
        // 原本2048pxノイズ格子をハッシュから復元し、GPUのバイリニア補間と同じ値で計算する (表は計算後に破棄)
        var tbl8 = new Uint8Array(2048 * 2048);
        for (by = 0; by < 2048; by++) for (bx = 0; bx < 2048; bx++) tbl8[by * 2048 + bx] = fastHash8(bx, by);
        var nSamp8 = function(x, y, ch) {
          var ix = Math.floor(x); var iy = Math.floor(y); var fx = x - ix; var fy = y - iy;
          if (ch === 1) { ix = (ix & 2047) + 731; iy = (iy & 2047) + 1297; }
          var r0 = (iy & 2047) * 2048; var r1 = ((iy + 1) & 2047) * 2048; var c0 = ix & 2047; var c1 = (ix + 1) & 2047;
          return ((tbl8[r0 + c0] * (1.0 - fx) + tbl8[r0 + c1] * fx) * (1.0 - fy) + (tbl8[r1 + c0] * (1.0 - fx) + tbl8[r1 + c1] * fx) * fy) / 255.0;
        };
        var fbm8 = function(x, y) {
          var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
          return 0.5 * nSamp8(x, y, 0) + 0.25 * nSamp8(x2, y2, 0) + 0.125 * nSamp8(x, y, 1) + 0.0625 * nSamp8(1.6 * x2 - 1.2 * y2, 1.2 * x2 + 1.6 * y2, 0);
        };
        var sq8 = function(v) { var k = 1.0 - Math.abs(v * 2.0 - 1.0); return k * k; };
        var rid8 = function(x, y) {
          var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
          return 0.48 * sq8(nSamp8(x, y, 0)) + 0.26 * sq8(nSamp8(x2 * 1.1, y2 * 1.1, 0)) + 0.16 * sq8(nSamp8(x, y, 1)) + 0.10 * sq8(nSamp8((1.6 * x2 - 1.2 * y2) * 1.15, (1.2 * x2 + 1.6 * y2) * 1.15, 0));
        };
        var ss8 = function(e0, e1, v) {
          var t = clampNum((v - e0) / (e1 - e0), 0.0, 1.0);
          return t * t * (3.0 - 2.0 * t);
        };
        var centerX8 = function(z) {
          var nearLeftExit = -ss8(16.0, 5.5, z) * 11.5;
          var mbz = (z - 21.5) * 0.095;
          var midRightBulge = Math.exp(-mbz * mbz) * 5.6;
          var centerBackGuide = -ss8(26.0, 54.0, z) * 0.8;
          return -1.2 + nearLeftExit + midRightBulge + centerBackGuide + Math.sin(z * 0.08) * 0.85;
        };
        for (by = 0; by < BAKE_SIZE; by++) {
          // 手前ほど細かい配分 (奥行き: 平方根、横: ±150mまで有理式)
          var v8 = (by + 0.5) / BAKE_SIZE;
          var wz8 = -10.0 + v8 * v8 * 180.0;
          var cx8 = centerX8(wz8);
          var c16 = clampNum(Math.round(((cx8 + 20.0) / 40.0) * 65535.0), 0, 65535);
          for (bx = 0; bx < BAKE_SIZE; bx++) {
            var s8 = ((bx + 0.5) / BAKE_SIZE) * 2.0 - 1.0;
            var wx8 = 30.0 * s8 / (1.0 - 0.8 * Math.abs(s8));
            var dx8 = Math.abs(wx8 - cx8);
            var n1 = fbm8(wx8 * 0.18 + 2.1, wz8 * 0.18 + 4.3);
            var n2 = rid8(wx8 * 0.48 - 1.7, wz8 * 0.48 - 3.2);
            var n3 = rid8(wx8 * 1.45 + 3.4, wz8 * 1.45 + 1.2);
            var chW = 8.2 + Math.sin(wz8 * 0.09) * 1.8 + n1 * 2.2;
            var centerCore = ss8(chW * 0.58, 0.0, dx8) * 1.35;
            var deepTrough = -ss8(chW, 1.4, dx8) * (2.85 + n1 * 0.55) - centerCore;
            var sideGorge = ss8(chW - 1.5, chW + 14.0, dx8) * (3.8 + n2 * 3.2);
            var farRidge = rid8(wx8 * 0.042 + 1.4, wz8 * 0.042 - 0.8);
            var farFoot = fbm8(wx8 * 0.085 - 2.1, wz8 * 0.085 - 1.3);
            var vSlope = clampNum((dx8 - 3.5) * 0.28, 0.0, 9.5);
            var farFade = ss8(166.0, 96.0, wz8);
            var farCliff = ss8(32.0, 115.0, wz8) * farFade * (vSlope + ss8(3.0, 15.0, dx8) * (farRidge * 7.5 + farFoot * 3.8));
            var edgeJag = (n1 - 0.5) * 1.15 + (n2 - 0.5) * 0.55;
            var shoreLX = (wz8 - 4.4) * 1.18 + 0.35 + edgeJag;
            var backCutZ = 10.85 + Math.sin(wx8 * 0.48) * 0.85 + (n1 - 0.5) * 0.8;
            var flatM = ss8(shoreLX - 2.6, shoreLX + 1.9, wx8) * ss8(backCutZ + 4.4, backCutZ - 1.8, wz8);
            var bankCr = ss8(shoreLX - 0.8, shoreLX + 3.2, wx8) * ss8(backCutZ + 1.6, 4.2, wz8);
            var shelfH = 0.15 + bankCr * 0.38 + (n2 - 0.38) * 0.30 + (n3 - 0.5) * 0.14;
            var rEdgeX = 9.6 + Math.sin(wz8 * 0.15 + 0.6) * 1.2 + edgeJag * 1.1;
            var rMask = ss8(rEdgeX - 2.0, rEdgeX + 2.2, wx8) * ss8(8.5, 13.5, wz8) * ss8(46.0, 28.0, wz8);
            var rH = 0.34 + ss8(rEdgeX, rEdgeX + 9.0, wx8) * 1.85 + (n2 - 0.38) * 0.38 + (n3 - 0.5) * 0.16;
            var lEdgeX = cx8 - 5.2 - ss8(22.0, 56.0, wz8) * 8.2 + Math.sin((wz8 - 24.0) * 0.16) * 0.9 + edgeJag * 1.1;
            var lMask = ss8(lEdgeX + 2.2, lEdgeX - 1.8, wx8) * ss8(12.5, 17.5, wz8);
            var lH = 0.45 + ss8(24.0, 68.0, wz8) * 0.85 + ss8(lEdgeX, lEdgeX - 8.0, wx8) * 0.85 + (n2 - 0.4) * 0.35;
            var openB = ss8(cx8 - 8.5, cx8 - 3.5, wx8) * ss8(rEdgeX + 1.0, rEdgeX - 2.5, wx8) * ss8(34.0, 22.0, wz8);
            var baseB = deepTrough + sideGorge * (1.0 - openB) + farCliff;
            var nearDM = ss8(cx8 - 4.5, cx8 - 1.0, wx8) * ss8(shoreLX + 0.4, shoreLX - 2.6, wx8) * ss8(5.5, 9.5, wz8) * ss8(16.5, 11.5, wz8);
            baseB = mixNum(baseB, -2.25 + (n1 - 0.5) * 0.35, nearDM * 0.85);
            var resB = mixNum(baseB, shelfH, flatM);
            var lxR = (wx8 + 1.15 - (wz8 - 6.8) * 0.45) / 1.45;
            var lzR = (wz8 - 6.95) / 1.55;
            var cutLobe = ss8(1.42, 0.18, Math.sqrt(lxR * lxR + lzR * lzR) + (n1 - 0.5) * 0.26);
            resB = mixNum(resB, -0.36 + (n1 - 0.5) * 0.15, cutLobe);
            resB = mixNum(resB, Math.max(rH, farCliff * 0.92), rMask);
            resB = mixNum(resB, Math.max(lH, farCliff), lMask);
            var q16a = clampNum(Math.round(((resB + 6.0) / 40.0) * 65535.0), 0, 65535);
            idx = (by * BAKE_SIZE + bx) * 4;
            bytes[idx] = (q16a >> 8) & 255;
            bytes[idx + 1] = q16a & 255;
            bytes[idx + 2] = (c16 >> 8) & 255;
            bytes[idx + 3] = c16 & 255;
          }
        }
      } else if (sk === 9 || sk === 10) {
        for (by = 0; by < BAKE_SIZE; by++) {
          var wz = -10.0 + (by / (BAKE_SIZE - 1)) * 70.0;
          for (bx = 0; bx < BAKE_SIZE; bx++) {
            var wx = -35.0 + (bx / (BAKE_SIZE - 1)) * 70.0;
            var zSh = evalShorelineZJS(sk, wx);
            var sdfNorm = clampNum(Math.round(((wz - zSh) / 20.0 + 0.5) * 255.0), 0, 255);
            var slopeF = sk === 9 ? 0.14 : 0.12;
            var slopeA = sk === 9 ? 0.077 : 0.102;
            var gradX = Math.cos(wx * slopeF + (sk === 9 ? 0.4 : 0.5)) * slopeA;
            var lenG = Math.sqrt(gradX * gradX + 1.0) || 1.0;
            idx = (by * BAKE_SIZE + bx) * 4;
            bytes[idx] = sdfNorm;
            bytes[idx + 1] = Math.round(((gradX / lenG) * 0.5 + 0.5) * 255.0);
            bytes[idx + 2] = Math.round(((1.0 / lenG) * 0.5 + 0.5) * 255.0);
            bytes[idx + 3] = (wz > 24.5 && wz < 31.0) ? 255 : 96;
          }
        }
      } else {
        for (by = 0; by < BAKE_SIZE; by++) {
          for (bx = 0; bx < BAKE_SIZE; bx++) {
            idx = (by * BAKE_SIZE + bx) * 4;
            bytes[idx] = 128;
            bytes[idx + 1] = 128;
            bytes[idx + 2] = 255;
            bytes[idx + 3] = 128;
          }
        }
      }
      this.bakeCache.set(sk, bytes);
      return bytes;
    },

    getShoreLut: function(spotIdx) {
      var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
      if (this.shoreLutCache.has(sk)) return this.shoreLutCache.get(sk);
      var preset = getPreset(sk);
      var arr = new Float32Array(LUT_SAMPLES * 4);
      var sMin = preset.shoreRange.at(0);
      var sMax = preset.shoreRange.at(1);
      var i = 0;
      for (i = 0; i < LUT_SAMPLES; i++) {
        var t = i / (LUT_SAMPLES - 1);
        var x = mixNum(sMin, sMax, t);
        var z = evalShorelineZJS(sk, x);
        var dzdx = (evalShorelineZJS(sk, x + 0.5) - evalShorelineZJS(sk, x - 0.5));
        arr[i * 4 + 0] = z;
        arr[i * 4 + 1] = dzdx;
        arr[i * 4 + 2] = preset.waterLevelY;
        arr[i * 4 + 3] = 1.0;
      }
      this.shoreLutCache.set(sk, arr);
      return arr;
    },

    getRidgeLut: function(spotIdx) {
      var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
      if (this.ridgeLutCache.has(sk)) return this.ridgeLutCache.get(sk);
      var preset = getPreset(sk);
      var arr = new Float32Array(LUT_SAMPLES * 4);
      var azMin = preset.ridgeAzRange.at(0);
      var azMax = preset.ridgeAzRange.at(1);
      var i = 0;
      for (i = 0; i < LUT_SAMPLES; i++) {
        var t = i / (LUT_SAMPLES - 1);
        var az = mixNum(azMin, azMax, t);
        var rh = evalRidgeHeightJS(sk, az);
        arr[i * 4 + 0] = rh.at(0);
        arr[i * 4 + 1] = rh.at(1);
        arr[i * 4 + 2] = sk === 7 ? 1.0 : 0.0;
        arr[i * 4 + 3] = 1.0;
      }
      this.ridgeLutCache.set(sk, arr);
      return arr;
    },

    tetraGridCache: null,

    getTetraGrid: function() {
      if (this.tetraGridCache) return this.tetraGridCache;
      var N = 64;
      var arr = new Float32Array(N * N * N);
      var minC = -1.7;
      var step = 3.4 / (N - 1);
      var sminT = function(a, b, k) {
        var h = clampNum(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
        return mixNum(b, a, h) - k * h * (1.0 - h);
      };
      var sdCone = function(r, h) {
        var halfH = 0.59;
        var qx = r;
        var qy = h - halfH;
        var r1 = 0.50;
        var r2 = 0.268;
        var k1x = r2;
        var k1y = halfH;
        var k2x = r2 - r1;
        var k2y = 2.0 * halfH;
        var capR = qy < 0.0 ? r1 : r2;
        var cax = qx - Math.min(qx, capR);
        var cay = Math.abs(qy) - halfH;
        var tProj = clampNum(((k1x - qx) * k2x + (k1y - qy) * k2y) / Math.max(1e-5, k2x * k2x + k2y * k2y), 0.0, 1.0);
        var cbx = qx - k1x + k2x * tProj;
        var cby = qy - k1y + k2y * tProj;
        var s = (cbx < 0.0 && cay < 0.0) ? -1.0 : 1.0;
        var d2a = cax * cax + cay * cay;
        var d2b = cbx * cbx + cby * cby;
        return s * Math.sqrt(Math.min(d2a, d2b)) - 0.022;
      };
      var sdLeg = function(px, py, pz, dx, dy, dz) {
        var h = px * dx + py * dy + pz * dz;
        var qx = px - dx * h;
        var qy = py - dy * h;
        var qz = pz - dz * h;
        var r = Math.sqrt(qx * qx + qy * qy + qz * qz);
        var dCone = sdCone(r, h);
        var dTip = h - 1.162;
        var dChamfer = (dCone + dTip) * 0.70710678 + 0.016;
        return Math.max(Math.max(dCone, dTip), dChamfer);
      };
      var iz = 0; var iy = 0; var ix = 0;
      for (iz = 0; iz < N; iz++) {
        var pz = minC + iz * step;
        var zOff = iz * N * N;
        for (iy = 0; iy < N; iy++) {
          var py = minC + iy * step;
          var yOff = zOff + iy * N;
          for (ix = 0; ix < N; ix++) {
            var px = minC + ix * step;
            var d0 = sdLeg(px, py, pz, 0.0, 1.0, 0.0);
            var d1 = sdLeg(px, py, pz, 0.0, -0.33333334, -0.94280904);
            var d2 = sdLeg(px, py, pz, 0.81649658, -0.33333334, 0.47140452);
            var d3 = sdLeg(px, py, pz, -0.81649658, -0.33333334, 0.47140452);
            arr[yOff + ix] = sminT(sminT(d0, d1, 0.095), sminT(d2, d3, 0.095), 0.095);
          }
        }
      }
      this.tetraGridCache = arr;
      return arr;
    },

    computeEnvState: function(params, targetW, targetH) {
      var sk = clampNum(Math.round(Number(params.spotIdx) || 0), 0, 10);
      var preset = getPreset(sk);
      var tMode = Number(params.timeMode) || 0.0;
      var season = Number(params.season) || 0.0;
      var timeSec = Number(params.time) || 0.0;
      var waveAmp = Number(params.waveAmp) || 0.3;
      // fishing.txt は台風で最大4.2を渡すが、原本 SPOT 0 / 4 の波は約2.1まで。超えた分を滑らかに収めて、視点が波に沈むのを防ぐ
      if ((sk === 0 || sk === 4) && waveAmp > 1.2) waveAmp = 1.2 + 0.90 * (1.0 - Math.exp(-(waveAmp - 1.2) / 1.4));
      if (sk === 6 && waveAmp > 0.8) waveAmp = 0.8 + 0.35 * (1.0 - Math.exp(-(waveAmp - 0.8) / 1.0)); // 原本 SPOT 6 (湖) の波は約1.05まで
      var moonPhase = Number(params.moonPhase) || 0.5;
      var wA = params.weatherA || new Array(0.0, 0.0, 0.0, 0.0);
      var wB = params.weatherB || new Array(0.0, 0.0, 0.0, 0.0);
      var lA = params.lightA || new Array(0.0, 0.0, 0.0, 0.22);
      var lB = params.lightB || new Array(0.0, 0.0, 0.0, 0.0);
      var bA = params.boatA || new Array(0.0, 0.0, 0.0, 48.0);
      var pitchOff = Number(params.pitchOffset) || 0.0;
      var lineSlack = Number(params.lineSlack) || 0.0;

      // seaCondCode と純粋霧濃度の分離 (fishing.txt 互換)
      var rawFog = Number(wA.at(2)) || 0.0;
      var seaCondCode = 0.0;
      var pureFog = rawFog;
      if (rawFog > 1.5) {
        seaCondCode = rawFog;
        pureFog = 0.0;
      }
      var cloudy = Number(wA.at(0)) || 0.0;
      var rain = Number(wA.at(1)) || 0.0;
      var thunder = Number(wA.at(3)) || 0.0;
      var snow = preset.isMagma ? 0.0 : (Number(wB.at(0)) || 0.0);
      var windX = Number(wB.at(1)) || 0.0;
      var midsum = Number(wB.at(2)) || 0.0;
      var stanceNorm = clampNum(Number(wB.at(3)) || 0.0, -1.0, 1.0);

      var badSky = clampNum(cloudy * 0.55 + rain * 0.78 + pureFog * 0.72 + thunder * 0.88 + snow * 0.76, 0.0, 1.0);
      var isSpring = Math.abs(season - 0.0) < 0.2;
      var isSummer = Math.abs(season - 1.0) < 0.2;
      var isAutumn = Math.abs(season - 2.0) < 0.2;
      var isWinter = Math.abs(season - 3.0) < 0.2;
      var moonIllum = clampNum(0.5 - 0.5 * Math.cos(moonPhase * 6.283185), 0.0, 1.0);
      var moonBright = moonIllum > 1e-4 ? Math.pow(moonIllum, 2.1) : 0.0;
      var nightMoonMul = tMode > 2.5 ? (0.09 + 0.58 * moonBright) : 1.0;

      // 太陽方向・光色・空色 (SPOT 7 は全時間帯で青空化禁止!)
      var sunDir;
      var sunCol;
      var zenith;
      var horizon;
      var twilight;
      var sunInt = 1.0;
      var isSnowW = snow > 0.5;

      if (preset.isMagma) {
        // 特別保護: 灼熱マグマ火口湖は常に赤黒い火山灰雲 & magmaSky を維持
        sunDir = normalizeVec3(0.18, 0.30, 0.93);
        sunCol = new Array(3.60, 1.25, 0.32);
        zenith = new Array(0.14, 0.015, 0.008);
        horizon = new Array(0.94, 0.28, 0.04);
        twilight = new Array(1.00, 0.27, 0.00);
        sunInt = 1.25;
      } else {
        var seasonSunY = isSummer ? 0.36 : (isAutumn ? 0.25 : (isWinter ? 0.21 : 0.30));
        var seasonSunX = isSummer ? 0.28 : (isWinter ? 0.36 : 0.32);
        var summerBoost = isSummer ? 1.48 : 1.14;
        sunDir = normalizeVec3(seasonSunX, seasonSunY, 0.90);
        sunCol = isWinter
          ? new Array(4.20 * summerBoost, 4.05 * summerBoost, 3.85 * summerBoost)
          : new Array(4.60 * summerBoost, 4.30 * summerBoost, 3.80 * summerBoost);
        zenith = new Array(0.032, 0.155, 0.485);
        horizon = new Array(0.46, 0.72, 0.92);
        twilight = new Array(0.54, 0.46, 0.68);
        if (tMode > 2.5) {
          var skyMoonK = mixNum(0.12, 0.72, moonBright);
          sunDir = normalizeVec3(-0.22, 0.26, 0.94);
          sunCol = new Array(0.62 * (0.06 + 0.68 * moonBright), 0.72 * (0.06 + 0.68 * moonBright), 0.92 * (0.06 + 0.68 * moonBright));
          zenith = new Array(0.0018 * skyMoonK + 0.0012, 0.0042 * skyMoonK + 0.0024, 0.016 * skyMoonK + 0.0055);
          horizon = new Array(0.012 * skyMoonK + 0.004, 0.026 * skyMoonK + 0.007, 0.056 * skyMoonK + 0.014);
          twilight = new Array(0.015, 0.028, 0.055);
        } else if (tMode > 1.5) {
          sunDir = normalizeVec3(-0.30, 0.13, 0.94);
          sunCol = new Array(3.45, 1.52, 0.48);
          zenith = new Array(0.042, 0.088, 0.32);
          horizon = new Array(1.12, 0.44, 0.12);
          twilight = new Array(0.58, 0.26, 0.44);
        } else if (tMode > 0.5) {
          sunDir = normalizeVec3(0.28, 0.15, 0.95);
          sunCol = new Array(3.05, 2.18, 1.38);
          zenith = new Array(0.075, 0.245, 0.62);
          horizon = new Array(1.08, 0.66, 0.36);
          twilight = new Array(0.54, 0.46, 0.68);
        }
        if (isSnowW && tMode < 2.5) {
          zenith = new Array(mixNum(zenith.at(0), 0.18, 0.75), mixNum(zenith.at(1), 0.25, 0.75), mixNum(zenith.at(2), 0.34, 0.75));
          horizon = new Array(mixNum(horizon.at(0), 0.58, 0.80), mixNum(horizon.at(1), 0.66, 0.80), mixNum(horizon.at(2), 0.76, 0.80));
        }
      }

      // 船体揺れ (SPOT 3: 原本6DoF物理・うねり・スラム衝撃・よろけ復帰)
      var boatHeaveY = 0.0;
      var boatPitch = 0.0;
      var boatRoll = 0.0;
      var slamShock = 0.0;
      var staggerDipY = 0.0;
      var staggerShiftX = 0.0;
      if (preset.isOffshore) {
        var offStorm = clampNum((waveAmp - 0.28) / 1.55, 0.0, 1.0);
        var offAmp = 0.35 + Math.pow(offStorm, 1.15) * 2.15;
        var offSpd = mixNum(0.82, 1.32, offStorm);
        var seaEncPh = timeSec * (0.72 + offStorm * 0.52);
        var swellRaw = Math.sin(seaEncPh * 0.44) * 0.68 + Math.sin(timeSec * 0.88 * offSpd + 0.7) * 0.32;
        var gravSwell = swellRaw < 0.0 ? swellRaw * 1.42 : swellRaw * 0.90;
        var slamSlot = Math.floor(timeSec * 0.115);
        var slamPh = (timeSec * 0.115) - slamSlot;
        var slamRawSin = Math.sin(slamSlot * 127.1 + 13.7 * 311.7) * 43758.5453123;
        var slamRnd = slamRawSin - Math.floor(slamRawSin);
        var slamActive = (slamRnd >= 0.20 ? 1.0 : 0.0) * clampNum((offStorm - 0.06) / 0.40, 0.0, 1.0);
        var crestLift = (slamPh <= 0.26 ? Math.sin(clampNum(slamPh / 0.26, 0.0, 1.0) * 3.14159) : 0.0) * slamActive * (0.85 + offStorm * 1.45);
        var slamHit = Math.exp(-Math.pow((slamPh - 0.28) * 16.0, 2.0)) * slamActive * (0.95 + offStorm * 1.55);
        var slamBounce = (slamPh >= 0.28 ? Math.exp(-Math.max(0.0, slamPh - 0.28) * 7.5) * Math.cos((slamPh - 0.28) * 38.0) : 0.0) * slamActive * (0.50 + offStorm * 0.80);
        var staggerRec = clampNum((slamPh - 0.26) / 0.10, 0.0, 1.0) * Math.pow(Math.max(0.0, 1.0 - clampNum((slamPh - 0.36) / 0.42, 0.0, 1.0)), 1.45) * slamActive * (0.55 + offStorm * 0.95);
        var stagFrac = (slamRnd * 19.3) - Math.floor(slamRnd * 19.3);
        var stagSign = stagFrac > 0.5 ? 1.0 : -1.0;
        staggerDipY = -Math.sin(clampNum((slamPh - 0.27) / 0.34, 0.0, 1.0) * 3.14159) * staggerRec * 0.52;
        staggerShiftX = stagSign * Math.sin(clampNum((slamPh - 0.27) / 0.44, 0.0, 1.0) * 3.14159) * staggerRec * 0.40;
        boatRoll = (Math.sin(timeSec * 0.68 * offSpd + 0.45) * 0.032 + Math.sin(seaEncPh * 0.33) * 0.014) * offAmp + stagSign * slamHit * 0.028;
        boatPitch = (Math.cos(seaEncPh * 0.44 - 0.25) * 0.135 + Math.cos(timeSec * 0.96 * offSpd) * 0.052) * offAmp - crestLift * 0.095 + (slamHit + slamBounce * 0.4) * 0.185;
        boatHeaveY = clampNum((gravSwell * 1.72 + Math.sin(timeSec * 1.18 * offSpd) * 0.38) * offAmp + crestLift * 1.25 - (slamHit * 1.38 - slamBounce * 0.40), -3.8, 4.8);
        slamShock = slamHit;
      }

      // カメラ計算 (WGSLとThree.jsで100%共有)
      var camPanYaw = clampNum(Number(lA.at(0)) || 0.0, -1.0, 1.0) * preset.yawScale + preset.threeYawOff;
      var basePitch = preset.basePitch + clampNum(pitchOff, -0.35, 0.25) + (preset.isOffshore ? (boatPitch * 0.82) : boatPitch);
      var camX = preset.camPos.at(0) + stanceNorm * preset.stanceScale + (preset.isOffshore ? (boatRoll * 0.75 + staggerShiftX * 0.65) : 0.0);
      var camY = preset.camPos.at(1) + clampNum(Number(lA.at(1)) || 0.0, -1.0, 1.0) * preset.camYScale + (preset.isOffshore ? (boatHeaveY * 0.88 + staggerDipY * 0.45) : boatHeaveY);
      if (preset.isOffshore && camY < 1.15) camY = 1.15;
      var camZ = preset.camPos.at(2);

      // ヘッドライト (母艦パラメータ優先 + 夜間補助)
      var hlPower = Math.max(0.0, Number(lA.at(2)) || 0.0);
      var gearLight = hlPower; // 釣り具の明るさは全マップで同じ値を使う
      if ((sk === 0 || sk === 4 || sk === 6) && tMode <= 0.5) hlPower = 0.0;
      var syPan = Math.sin(camPanYaw);
      var cyPan = Math.cos(camPanYaw);
      var hlAim = normalizeVec3(syPan, basePitch - 0.03, cyPan);

      var seasonExpo = isSummer ? 1.02 : 0.95;
      var expo = (tMode > 2.5 ? (preset.expoBase * 0.94) : (tMode > 0.5 ? (preset.expoBase * 1.06) : preset.expoBase)) * (tMode > 2.5 ? 1.0 : seasonExpo);
      if (preset.isMagma) {
        expo = tMode > 2.5 ? 1.20 : (tMode > 0.5 ? 1.32 : 1.26);
      }
      if (sk === 0 || sk === 6) expo = (tMode > 2.5 ? 1.12 : (tMode > 0.5 ? 1.46 : 1.36) * (isSummer ? 0.98 : 0.94)); // 原本 SPOT0 / SPOT6 の露出
      if (sk === 4) expo = 1.02 * (tMode > 2.5 ? 1.12 : (tMode > 0.5 ? 1.52 : 1.48) * (isSummer ? 1.04 : 0.96)); // 原本 SPOT4 の露出
      var bloomGain = tMode > 1.5 ? preset.bloomGainNight : preset.bloomGainDay;

      // 季節の植生ティント
      var folTint = isSpring
        ? new Array(0.65, 0.78, 0.42)
        : (isAutumn ? new Array(0.86, 0.36, 0.12) : (isWinter ? new Array(0.46, 0.44, 0.42) : new Array(0.18, 0.46, 0.20)));

      // Float32Array(384) へ正確にパック (1,536 bytes)
      var f = this.uData;
      // [0..51] 母艦コア (208 B)
      f[0] = targetW; f[1] = targetH; f[2] = timeSec; f[3] = waveAmp;
      f[4] = tMode; f[5] = sk; f[6] = Number(params.floatShape) || 0.0; f[7] = Number(params.polarized) || 0.0;
      f[8] = moonPhase; f[9] = season; f[10] = pitchOff; f[11] = lineSlack;
      f[12] = cloudy; f[13] = rain; f[14] = pureFog; f[15] = thunder;
      f[16] = snow; f[17] = windX; f[18] = midsum; f[19] = stanceNorm;
      f[20] = Number(bA.at(0)) || 0.0; f[21] = Number(bA.at(1)) || 0.0; f[22] = Number(bA.at(2)) || 0.0; f[23] = Number(bA.at(3)) || 48.0;
      f[24] = Number(lA.at(0)) || 0.0; f[25] = Number(lA.at(1)) || 0.0; f[26] = hlPower; f[27] = Number(lA.at(3)) || 0.22;
      f[28] = Number(lB.at(0)) || 0.0; f[29] = Number(lB.at(1)) || 0.0; f[30] = Number(lB.at(2)) || 0.0; f[31] = Number(lB.at(3)) || 0.0;
      var rodA = params.rodA || new Array(0.8, 0.0, 0.65, 0.5);
      var rodB = params.rodB || new Array(0.72, 0.25, 0.0, 0.0);
      var fltA = params.floatA || new Array(0.5, 0.4, 0.0, 0.0);
      var fshA = params.fishA || new Array(0.5, 0.5, 0.0, 1.0);
      var fshB = params.fishB || new Array(0.0, 0.4, 0.0, 0.0);
      f[32] = rodA.at(0); f[33] = rodA.at(1); f[34] = rodA.at(2); f[35] = rodA.at(3);
      f[36] = rodB.at(0); f[37] = rodB.at(1); f[38] = rodB.at(2); f[39] = rodB.at(3);
      f[40] = fltA.at(0); f[41] = fltA.at(1); f[42] = fltA.at(2); f[43] = fltA.at(3);
      f[44] = fshA.at(0); f[45] = fshA.at(1); f[46] = fshA.at(2); f[47] = fshA.at(3);
      f[48] = fshB.at(0); f[49] = fshB.at(1); f[50] = fshB.at(2); f[51] = fshB.at(3);

      // [52..99] JS事前ベイク環境 & カメラ (192 B)
      f[52] = camX; f[53] = camY; f[54] = camZ; f[55] = preset.fovScale;
      f[56] = camPanYaw; f[57] = basePitch; f[58] = boatRoll; f[59] = gearLight;
      f[60] = hlAim.at(0); f[61] = hlAim.at(1); f[62] = hlAim.at(2); f[63] = hlPower;
      f[64] = boatHeaveY; f[65] = boatPitch; f[66] = boatRoll; f[67] = slamShock;
      f[68] = sunDir.at(0); f[69] = sunDir.at(1); f[70] = sunDir.at(2); f[71] = sunInt;
      f[72] = sunCol.at(0); f[73] = sunCol.at(1); f[74] = sunCol.at(2); f[75] = nightMoonMul;
      f[76] = zenith.at(0); f[77] = zenith.at(1); f[78] = zenith.at(2); f[79] = badSky;
      f[80] = horizon.at(0); f[81] = horizon.at(1); f[82] = horizon.at(2); f[83] = pureFog;
      f[84] = twilight.at(0); f[85] = twilight.at(1); f[86] = twilight.at(2); f[87] = seaCondCode;
      f[88] = preset.deepWater.at(0); f[89] = preset.deepWater.at(1); f[90] = preset.deepWater.at(2); f[91] = preset.waterLevelY;
      f[92] = preset.sssCol.at(0); f[93] = preset.sssCol.at(1); f[94] = preset.sssCol.at(2); f[95] = expo;
      f[96] = preset.bloomThresh; f[97] = bloomGain; f[98] = preset.satBase; f[99] = preset.lensWetGain;

      // [100..383] 事前ベイク地形 / 山稜 / 環境 LUT (1,136 B)
      var sMin = preset.shoreRange.at(0);
      var sMax = preset.shoreRange.at(1);
      var azMin = preset.ridgeAzRange.at(0);
      var azMax = preset.ridgeAzRange.at(1);
      f[100] = sMin; f[101] = 1.0 / Math.max(1e-4, sMax - sMin);
      f[102] = azMin; f[103] = 1.0 / Math.max(1e-4, azMax - azMin);
      // u_spotParams[0..2]
      var beamPhase = timeSec * 1.10;
      f[104] = Math.sin(beamPhase); f[105] = Math.cos(beamPhase);
      f[106] = sk === 8 ? Math.max(0.65, 1.0 + waveAmp * 0.45) : 1.0;
      f[107] = preset.isMagma ? 1.0 : 0.0;
      f[108] = preset.isLake ? 1.0 : 0.0;
      f[109] = preset.isOcean ? 1.0 : 0.0;
      f[110] = preset.isOffshore ? 1.0 : 0.0;
      f[111] = preset.hasGulls ? 1.0 : 0.0;
      f[112] = 0.0; f[113] = 0.0; f[114] = params.isMobile ? 1.0 : 0.0; f[115] = 0.0;

      f.set(this.getShoreLut(sk), 116);
      f.set(this.getRidgeLut(sk), 244);
      // u_envLut[0..2]
      f[372] = preset.absorb.at(0); f[373] = preset.absorb.at(1); f[374] = preset.absorb.at(2); f[375] = isSummer ? 1.0 : 0.0;
      f[376] = folTint.at(0); f[377] = folTint.at(1); f[378] = folTint.at(2); f[379] = isWinter ? 1.0 : 0.0;
      f[380] = isSpring ? 1.0 : 0.0; f[381] = isAutumn ? 1.0 : 0.0; f[382] = moonBright; f[383] = 0.0;

      return {
        spotIdx: sk,
        preset: preset,
        camX: camX, camY: camY, camZ: camZ,
        camPanYaw: camPanYaw, basePitch: basePitch, fovScale: preset.fovScale,
        sunDir: sunDir, sunCol: sunCol, badSky: badSky,
        timeSec: timeSec, timeMode: tMode, waveAmp: waveAmp, windX: windX,
        polarized: Number(params.polarized) || 0.0,
        hlPower: hlPower, stanceNorm: stanceNorm, season: season,
        rain: rain, snow: snow, pureFog: pureFog, thunder: thunder
      };
    }
  };

  /* ==========================================================================
   * 4. WGSL 共通ヘッダー・Stage ① 背景＆水面 (fs_main)
   * ========================================================================== */
  var UNIFORM_STRUCT_WGSL =
    'struct Uniforms {' +
      'u_res: vec2<f32>, u_time: f32, u_waveAmp: f32,' +
      'u_timeMode: f32, u_spotIdx: f32, u_floatShape: f32, u_polarized: f32,' +
      'u_moonPhase: f32, u_season: f32, _pad0: vec2<f32>,' +
      'u_weatherA: vec4<f32>, u_weatherB: vec4<f32>, u_boatA: vec4<f32>, u_lightA: vec4<f32>, u_lightB: vec4<f32>,' +
      'u_rodA: vec4<f32>, u_rodB: vec4<f32>, u_floatA: vec4<f32>, u_fishA: vec4<f32>, u_fishB: vec4<f32>,' +
      'u_camPosFov: vec4<f32>, u_camAim: vec4<f32>, u_hlWorld: vec4<f32>, u_boatMotion: vec4<f32>,' +
      'u_sunDirInt: vec4<f32>, u_sunColor: vec4<f32>, u_skyZenith: vec4<f32>, u_skyHorizon: vec4<f32>,' +
      'u_skyTwilight: vec4<f32>, u_waterDeep: vec4<f32>, u_waterSssPost: vec4<f32>, u_postParams: vec4<f32>,' +
      'u_lutMeta: vec4<f32>, u_spotParams: array<vec4<f32>, 3>,' +
      'u_shoreLut: array<vec4<f32>, 32>, u_ridgeLut: array<vec4<f32>, 32>, u_envLut: array<vec4<f32>, 3>' +
    '};';

  var MAIN_WGSL_SRC =
    'override SPOT_IDX: f32 = 0.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;' +
    '@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;' +
    '@group(0) @binding(2) var u_noiseSamp: sampler;' +
    '@group(0) @binding(3) var u_bakeTex: texture_2d<f32>;' +
    '@group(0) @binding(4) var u_linSamp: sampler;' +
    'struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };' +
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
      'var pts = array<vec2<f32>, 6>(' +
        'vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),' +
        'vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)' +
      ');' +
      'let p = pts[vid]; var out: VsOut;' +
      'out.pos = vec4<f32>(p, 0.0, 1.0); out.v_uv = p * 0.5 + 0.5; return out;' +
    '}' +
    'const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123); }' +
    'fn noise(p: vec2<f32>) -> f32 { return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).r; }' +
    'fn fbm(p: vec2<f32>) -> f32 {' +
      'let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;' +
      'let p2 = OCT_ROT * p; let p3 = OCT_ROT * p2;' +
      'return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);' +
    '}' +
    'fn ridgedFbm(p_in: vec2<f32>) -> f32 {' +
      'let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.00048828125, 0.0).rg;' +
      'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0);' +
      'let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);' +
      'let n2 = 1.0 - abs(t0.g * 2.0 - 1.0);' +
      'let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
      'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;' +
    '}' +
    'fn rotY3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c); }' +
    'fn rotX3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c); }' +
    'fn rotZ3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0); }' +
    'fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 { let q = abs(p) - b; return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }' +
    'fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 { return sdBox3(p, b) - r; }' +
    'fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 { let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h); return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0))); }' +
    'fn sdTireZ3(p: vec3<f32>, R: f32, r: f32) -> f32 { return length(vec2<f32>(length(p.xy) - R, p.z)) - r; }' +
    'fn sdCapsule3(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {' +
      'let pa = p - a; let ba = b - a;' +
      'let h = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);' +
      'return length(pa - ba * h) - mix(r1, r2, h);' +
    '}' +
    'fn voronoiRockBlock(uv: vec2<f32>) -> vec3<f32> {' +
      'let n = floor(uv); let f = fract(uv); var d1 = 8.0; var d2 = 8.0; var cellId = 0.0;' +
      'for (var j: i32 = -1; j <= 1; j = j + 1) {' +
        'for (var i: i32 = -1; i <= 1; i = i + 1) {' +
          'let g = vec2<f32>(f32(i), f32(j)); let c = n + g; let rnd = hash21(c + vec2<f32>(4.1, 8.7));' +
          'let o = vec2<f32>(hash21(c + vec2<f32>(1.7, 5.3)), hash21(c + vec2<f32>(7.9, 2.1))) * 0.72 + 0.14;' +
          'let r = g + o - f; let d = dot(r, r);' +
          'if (d < d1) { d2 = d1; d1 = d; cellId = rnd; } else if (d < d2) { d2 = d; }' +
        '}' +
      '}' +
      'return vec3<f32>(cellId, sqrt(max(0.0, d2)) - sqrt(max(0.0, d1)), sqrt(max(0.0, d1)));' +
    '}' +
    'fn applySkyLightning(skyIn: vec3<f32>, dir: vec3<f32>, wSpX: f32, time: f32, isMagma: bool) -> vec3<f32> {' +
      'var sky = skyIn; if (dir.y <= -0.01) { return sky; }' +
      'let ltSlot = floor(time * 0.25); let ltPhase = fract(time * 0.25);' +
      'let ltRnd = hash21(vec2<f32>(ltSlot, 19.7));' +
      'if (ltRnd > 0.38 && ltPhase < 0.14) {' +
        'let subT = ltPhase / 0.14; let flash = (1.0 - subT) * (0.65 + 0.35 * sin(time * 64.0));' +
        'let bx = (ltRnd - 0.65) * 1.4 + sin(dir.y * 28.0 + ltSlot * 3.1) * 0.045 + sin(dir.y * 74.0 + ltSlot * 9.7) * 0.018;' +
        'let bolt = exp(-abs(wSpX - bx) * 85.0) * smoothstep(-0.01, 0.06, dir.y);' +
        'let glow = exp(-length(vec2<f32>(wSpX - bx, dir.y - 0.22)) * 2.8) * 0.45;' +
        'let lCol = select(vec3<f32>(0.76, 0.86, 1.0), vec3<f32>(1.0, 0.48, 0.22), isMagma);' +
        'sky = sky + lCol * (bolt * 3.2 + glow) * flash;' +
      '}' +
      'return sky;' +
    '}' +
    'fn sampleShoreLut(x: f32) -> vec4<f32> {' +
      'let uT = clamp((x - u.u_lutMeta.x) * u.u_lutMeta.y, 0.0, 1.0) * 31.0;' +
      'let i0 = i32(floor(uT)); let i1 = min(31, i0 + 1);' +
      'return mix(u.u_shoreLut[i0], u.u_shoreLut[i1], fract(uT));' +
    '}' +
    'fn sampleRidgeLut(az: f32) -> vec2<f32> {' +
      'let uT = clamp((az - u.u_lutMeta.z) * u.u_lutMeta.w, 0.0, 1.0) * 31.0;' +
      'let i0 = i32(floor(uT)); let i1 = min(31, i0 + 1);' +
      'return mix(u.u_ridgeLut[i0].xy, u.u_ridgeLut[i1].xy, fract(uT));' +
    '}' +
    'fn ggxSeaSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {' +
      'let h = normalize(l + v);' +
      'let nDotH = max(dot(n, h), 0.0); let nDotL = max(dot(n, l), 0.0);' +
      'let nDotV = max(dot(n, v), 0.001); let vDotH = max(dot(v, h), 0.0);' +
      'let a = rough * rough; let a2 = a * a;' +
      'let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;' +
      'let dTerm = a2 / (3.14159265 * denom * denom + 1e-6);' +
      'let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
      'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));' +
      'let fTerm = f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0);' +
      'return (dTerm * gTerm * fTerm) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;' +
    '}' +
    'fn mapSeaCore(p: vec3<f32>, time: f32, amp: f32, detail4: bool) -> f32 {' +
      'let rawWind = abs(u.u_weatherB.y);' +
      'let windNorm = clamp(rawWind / 20.0, 0.0, 1.0);' +
      'let windWaveFloor = pow(max(0.0, windNorm), 1.65) * 1.45;' +
      'let effAmp = max(amp, windWaveFloor);' +
      'let calmDamp = smoothstep(0.06, 0.42, effAmp);' +
      'let storm = clamp((effAmp - 0.95) / 2.4, 0.0, 1.0);' +
      'let isBliz = clamp((u.u_weatherB.x - 1.1) * 1.2, 0.0, 1.0);' +
      'let isMagma = (u.u_spotParams[0].w > 0.5);' +
      'let gustNoise = fbm(vec2<f32>(p.x * 0.014 - time * rawWind * 0.045, p.z * 0.022 + time * 0.08));' +
      'let gustMult = 1.0 + (gustNoise - 0.45) * 0.42 * windNorm;' +
      'let baseOmega = mix(0.52, select(0.46, 0.72, isBliz > 0.5), storm) * (0.86 + 0.34 * windNorm) * select(1.0, 0.28, isMagma);' +
      'let g1 = sin(p.z * 0.019 + time * baseOmega * 0.37 + sin(p.x * 0.013) * 0.9);' +
      'let g2 = sin(p.z * 0.011 + time * baseOmega * 0.23 + 1.7);' +
      'let setCycle = clamp((g1 * 0.55 + g2 * 0.45) * 0.5 + 0.5, 0.0, 1.0);' +
      'let waveSet = mix(1.0, mix(0.84 + 0.26 * setCycle, 0.64 + 0.56 * setCycle, storm), calmDamp);' +
      'let shoalBoost = 1.0 + smoothstep(62.0, 11.0, p.z) * (0.14 + storm * 0.52) * calmDamp;' +
      'let dTetra = max(0.0, p.z - 4.4);' +
      'let windMod = 0.72 + windNorm * 0.85;' +
      'let warp = (fbm(p.xz * 0.032) - 0.5) * (2.2 + windNorm * 1.1);' +
      'let ph1 = p.z * 0.135 + p.x * (0.045 + windNorm * 0.035) + warp + time * baseOmega * 1.22;' +
      'let ph2 = p.z * 0.225 - p.x * (0.085 + windNorm * 0.040) - warp * 0.7 + time * baseOmega * 1.54 + 1.1;' +
      'let ph3 = p.z * 0.068 + p.x * 0.028 + time * baseOmega * 0.82 - 0.6;' +
      'let steepK = 0.20 + windNorm * 0.14;' +
      'let troch1 = (sin(ph1) + steepK * sin(2.0 * ph1)) * 0.48;' +
      'let troch2 = (sin(ph2) + steepK * 0.85 * sin(2.0 * ph2)) * 0.30;' +
      'let troch3 = sin(ph3) * 0.32;' +
      'let clapotis1 = cos(dTetra * 0.34 + sin(p.x * 0.18) * 0.6) * sin(time * baseOmega * 1.15) * windMod * exp(-dTetra * 0.048);' +
      'let reflRebound = sin(dTetra * 0.26 - time * baseOmega * 0.95) * exp(-dTetra * 0.038);' +
      'let swellSum = ((troch1 + troch2 + troch3) * 0.78 + clapotis1 * 0.32 + reflRebound * 0.24) * 1.12;' +
      'let smoothCross = sin(p.x * 0.19 + p.z * 0.16 + time * (1.05 + windNorm * 0.5)) * cos(p.x * 0.16 - p.z * 0.21 + time * (0.88 + windNorm * 0.45));' +
      'let crossWeight = (0.04 + isBliz * 0.28 + storm * 0.16 + windNorm * 0.20) * effAmp * calmDamp;' +
      'let tetraBackwash = sin(p.x * 1.45 + sin(p.z * 0.9) * 1.6 - time * 2.4) * cos(p.z * 1.15 + time * 1.85) * exp(-dTetra * 0.14) * (0.04 + effAmp * 0.09) * calmDamp;' +
      'var h = swellSum * (effAmp * 0.86) * waveSet * shoalBoost * gustMult + smoothCross * crossWeight + tetraBackwash + u.u_waterDeep.w;' +
      'if (detail4 && !isMagma && (calmDamp > 0.03 || windNorm > 0.04)) {' +
        'let windAdv = vec2<f32>(-time * rawWind * 0.055, time * (0.28 + rawWind * 0.040));' +
        'let wUv = vec2<f32>(p.x * 0.62 + u.u_lightB.x * 4.2, p.z * 0.92) + windAdv;' +
        'let smoothChop = fbm(wUv * 0.48) * 0.48 + fbm(OCT_ROT * wUv * 1.18 + vec2<f32>(-time * 0.24, time * 0.18)) * 0.30 + fbm(wUv * 2.45 - vec2<f32>(time * 0.48, -time * 0.36)) * 0.15 + fbm(OCT_ROT * wUv * 4.8 + vec2<f32>(time * 0.75, time * 0.58)) * 0.07;' +
        'let nearReflRip = sin(p.x * 5.8 + cos(p.z * 4.6) * 1.4 - time * 3.1) * cos(p.z * 6.4 + time * 2.6) * exp(-dTetra * 0.22) * 0.014;' +
        'let chopEnergy = smoothstep(0.02, 0.50, windNorm) * (0.24 + windNorm * 0.95) * gustMult;' +
        'h = h + (smoothChop - 0.50) * min(0.48, max(effAmp, 0.18) * 0.20) * chopEnergy + nearReflRip * calmDamp;' +
      '}' +
      'return p.y - h;' +
    '}' +
    'fn mapLow(p: vec3<f32>, time: f32, amp: f32) -> f32 { return mapSeaCore(p, time, amp, false); }' +
    'fn mapHigh(p: vec3<f32>, time: f32, amp: f32) -> f32 { return mapSeaCore(p, time, amp, true); }' +
    'fn getSeaNormal(p: vec3<f32>, eps: f32, time: f32, amp: f32) -> vec3<f32> {' +
      'let dx = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - mapHigh(vec3<f32>(p.x - eps, p.y, p.z), time, amp);' +
      'let dz = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - mapHigh(vec3<f32>(p.x, p.y, p.z - eps), time, amp);' +
      'return normalize(vec3<f32>(dx, 2.0 * eps, dz));' +
    '}' +
    'fn raymarchSea(ori: vec3<f32>, dir: vec3<f32>, time: f32, amp: f32, pOut: ptr<function, vec3<f32>>) -> f32 {' +
      'let hOri = mapLow(ori, time, amp);' +
      'let mOri = select(ori, vec3<f32>(ori.x, ori.y + (0.65 - hOri), ori.z), hOri < 0.65);' +
      'var t = 0.5; var prevT = 0.5; var hitSea = false; var tLo = 0.5; var tHi = 1550.0;' +
      'for (var i: i32 = 0; i < 128; i = i + 1) {' +
        'let stepLen = max(0.22, t * 0.038); t = t + stepLen;' +
        'if (t > 1550.0) { break; }' +
        'if (mapHigh(mOri + dir * t, time, amp) <= 0.0) { hitSea = true; tLo = prevT; tHi = t; break; }' +
        'prevT = t;' +
      '}' +
      'if (!hitSea) { *pOut = mOri + dir * 1550.0; return 1550.0; }' +
      'for (var j: i32 = 0; j < 8; j = j + 1) {' +
        'let tMid = (tLo + tHi) * 0.5;' +
        'if (mapHigh(mOri + dir * tMid, time, amp) <= 0.0) { tHi = tMid; } else { tLo = tMid; }' +
      '}' +
      'let tBest = (tLo + tHi) * 0.5; *pOut = mOri + dir * tBest; return max(0.65, tBest);' +
    '}' +
    'fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32) -> vec3<f32> {' +
      'let y = max(e.y, 0.0);' +
      'let isMagma = (u.u_spotParams[0].w > 0.5);' +
      'var zenith = u.u_skyZenith.rgb;' +
      'var horizon = u.u_skyHorizon.rgb;' +
      'let sunCol = u.u_sunColor.rgb;' +
      'if (isMagma) {' +
        'var mSky = mix(zenith, horizon, smoothstep(0.55, 0.0, y));' +
        'let ashCloud = fbm(vec2<f32>(e.x * 2.8 + time * 0.04, e.z * 2.4 - time * 0.03) / (y + 0.35));' +
        'let lavaGlow = smoothstep(0.32, 0.0, y) * (0.45 + 0.55 * ashCloud);' +
        'mSky = mix(mSky, vec3<f32>(0.04, 0.03, 0.035), clamp(ashCloud * 0.65, 0.0, 0.72));' +
        'mSky = mSky + vec3<f32>(1.15, 0.34, 0.05) * lavaGlow * 0.55;' +
        'let ember = pow(max(0.0, noise(vec2<f32>(atan2(e.x, e.z) * 42.0 + time * 0.6, e.y * 42.0 - time * 1.8))), 12.0);' +
        'return mSky + vec3<f32>(1.0, 0.58, 0.14) * ember * 1.55;' +
      '}' +
      'let moonNightLum = u.u_envLut[2].z;' +
      'let optRay = 1.0 - exp(-y * 4.8);' +
      'var midSky = mix(horizon, zenith, 0.46);' +
      'if (timeMode > 0.5 && timeMode <= 2.5) {' +
        'midSky = mix(midSky, u.u_skyTwilight.rgb, 0.42 * (1.0 - badSky * 0.75));' +
      '}' +
      'var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);' +
      'let sDot = max(dot(e, sunDir), 0.0);' +
      'let mieForward = pow(sDot, 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;' +
      'let marineHaze = exp(-y * 22.0) * (1.0 - badSky * 0.55);' +
      'sky = mix(sky, horizon * 0.98 + sunCol * 0.25 * (0.06 + mieForward * 0.42), marineHaze * 0.18);' +
      'if (timeMode <= 2.5) {' +
        'let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
        'let sunCorona = (pow(sDot, 16.0) * 0.14 + pow(sDot, 140.0) * 0.55 + pow(sDot, 900.0) * 2.2) * (1.0 - badSky * 0.92);' +
        'sky = sky + sunCol * 0.24 * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);' +
      '} else {' +
        'let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
        'let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
        'let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);' +
        'sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
        'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);' +
        'let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);' +
        'let skyProj = (e.xz / max(0.18, e.y + 0.15));' +
        'let starGrid1 = skyProj * 290.0; let cell1 = floor(starGrid1); let rnd1 = hash21(cell1);' +
        'let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;' +
        'let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);' +
        'let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), fract(rnd1 * 37.3));' +
        'let starTwinkle = 0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2);' +
        'sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * (1.15 - moonNightLum * 0.55) + starTint * starDot1 * 1.45 * starTwinkle * smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);' +
      '}' +
      'if (e.y > 0.012) {' +
        'let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);' +
        'let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
        'let nBase = fbm(cUv * 2.2); let nBillow = ridgedFbm(cUv * 3.9); let nFine = fbm(OCT_ROT * cUv * 7.5);' +
        'let clDensity = nBase * 0.64 + nBillow * 0.26 + nFine * 0.10;' +
        'let sunStepUv = cUv + sunDir.xz * 0.045;' +
        'let clSunSample = fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32;' +
        'let clTrans = exp(-max(0.0, clSunSample - clDensity + 0.18) * 4.2);' +
        'let silverLining = (pow(sDot, 5.0) * 0.42 + pow(sDot, 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);' +
        'let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);' +
        'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 0.32, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
        'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));' +
        'if (timeMode > 2.5) { clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum; clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum; }' +
        'var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.18, 0.0, 1.0));' +
        'if (badSky > 0.1) { clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92); }' +
        'sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));' +
      '}' +
      'var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), u.u_weatherB.x > 0.5);' +
      'if (timeMode > 2.5) { overcastBase = vec3<f32>(0.025, 0.04, 0.07); }' +
      'sky = mix(sky, overcastBase, badSky * 0.78);' +
      'let pureFogSkyM = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);' +
      'if (pureFogSkyM > 0.05) {' +
        'let fogAmt = clamp(pureFogSkyM, 0.0, 1.0);' +
        'let fogWall = mix(0.68, 1.0, exp(-y * 3.4));' +
        'var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78);' +
        'if (timeMode > 1.5 && timeMode <= 2.5) { fogSkyCol = vec3<f32>(0.54, 0.46, 0.48); }' +
        'else if (timeMode > 2.5) { fogSkyCol = vec3<f32>(0.032, 0.044, 0.064); }' +
        'sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));' +
      '}' +
      'return sky;' +
    '}' +
    '/*W_BW_FN_S*/' +
    'fn sminTetra(a: f32, b: f32, k: f32) -> f32 {' +
      'let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);' +
      'return mix(b, a, h) - k * h * (1.0 - h);' +
    '}' +
    'fn sdCone2D(r: f32, h: f32, len: f32, r1: f32, r2: f32, bevel: f32) -> f32 {' +
      'let halfH = len * 0.5; let q = vec2<f32>(r, h - halfH);' +
      'let k1 = vec2<f32>(r2, halfH); let k2 = vec2<f32>(r2 - r1, 2.0 * halfH);' +
      'let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - halfH);' +
      'let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / max(1e-5, dot(k2, k2)), 0.0, 1.0);' +
      'let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);' +
      'return s * sqrt(min(dot(ca, ca), dot(cb, cb))) - bevel;' +
    '}' +
    'fn sdPhotoLeg(p: vec3<f32>, dir: vec3<f32>) -> f32 {' +
      'let h = dot(p, dir); let q = p - dir * h;' +
      'var ax = vec3<f32>(0.0, 1.0, 0.0);' +
      'if (abs(dir.y) > 0.9) { ax = vec3<f32>(0.0, 0.0, -1.0); }' +
      'let uV = normalize(cross(dir, ax)); let vV = cross(uV, dir);' +
      'let qu = dot(q, uV); let qv = dot(q, vV);' +
      'let rimNoise = (fbm(vec2<f32>(qu * 20.0, qv * 20.0)) - 0.5) * 0.018;' +
      'let pourFace = (fbm(vec2<f32>(qu * 14.0 + 3.1, qv * 14.0 - 1.7)) - 0.5) * 0.012 * smoothstep(1.06, 1.16, h);' +
      'let dCone = sdCone2D(length(q) + rimNoise * smoothstep(0.98, 1.16, h), h, 1.18, 0.50, 0.268, 0.022);' +
      'let dTip = h - 1.162 + pourFace + rimNoise * 0.40;' +
      'let dChamfer = (dCone + dTip) * 0.70710678 + 0.016;' +
      'return max(max(dCone, dTip), dChamfer);' +
    '}' +
    'fn sampleBakedTetra(p_in: vec3<f32>, sc: f32) -> vec2<f32> {' +
      'let p = p_in / sc; let r = length(p);' +
      'if (r > 1.65) { return vec2<f32>((r - 1.18) * sc, 1.0); }' +
      'let d0 = sdPhotoLeg(p, vec3<f32>(0.0, 1.0, 0.0));' +
      'let d1 = sdPhotoLeg(p, vec3<f32>(0.0, -0.33333334, -0.94280904));' +
      'let d2 = sdPhotoLeg(p, vec3<f32>(0.81649658, -0.33333334, 0.47140452));' +
      'let d3 = sdPhotoLeg(p, vec3<f32>(-0.81649658, -0.33333334, 0.47140452));' +
      'let dLegs = sminTetra(sminTetra(d0, d1, 0.095), sminTetra(d2, d3, 0.095), 0.095);' +
      'return vec2<f32>(dLegs * 0.85 * sc, clamp(length(p) * 1.12, 0.20, 1.0));' +
    '}' +
    'fn mapBreakwaterScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {' +
      '*matId = 1.0;' +
      'let deckJoint = smoothstep(0.024, 0.0, abs(fract(p.x * 0.50) - 0.5)) * 0.015;' +
      'let longJoint = smoothstep(0.018, 0.0, abs(p.z - 1.85)) * 0.008 * step(1.75, p.y);' +
      'var dWall = max(abs(p.y - 0.10) - 1.72, max(abs(p.x) - 22.0, p.z - 3.02)) + deckJoint + longJoint;' +
      'dWall = max(dWall, 0.25 - p.z);' +
      'let qCurb = abs(p - vec3<f32>(0.0, 1.89, 2.90)) - vec3<f32>(22.0, 0.09, 0.14);' +
      'let dCurb = length(max(qCurb, vec3<f32>(0.0))) + min(max(qCurb.x, max(qCurb.y, qCurb.z)), 0.0) - 0.018 + deckJoint;' +
      'let drainCellX = fract((p.x + 1.0) * 0.25) - 0.5;' +
      'let dDrain = length(max(abs(vec3<f32>(drainCellX * 4.0, p.y - 1.83, p.z - 2.90)) - vec3<f32>(0.11, 0.045, 0.24), vec3<f32>(0.0))) - 0.01;' +
      'dWall = min(dWall, max(dCurb, -dDrain));' +
      'let dBox = max(max(abs(p.x) - 24.0, abs(p.y - 0.525) - 3.125), abs(p.z - 4.60) - 4.40);' +
      'if (dBox > 0.65) { return min(dWall, dBox); }' +
      'var dTetra = 99.0; var bakedAoBest = 1.0;' +
      'let pitch = 2.08; let unitSc = 1.34;' +
      'if (p.y > -0.55 && p.y < 3.45 && p.z > 2.95 && p.z < 6.45) {' +
        'let topCell = floor(p.x / pitch);' +
        'for (var dx0: i32 = -1; dx0 <= 1; dx0 = dx0 + 1) {' +
          'let cid0 = topCell + f32(dx0);' +
          'let r0a = hash21(vec2<f32>(cid0, 8.9)); let r0b = hash21(vec2<f32>(cid0, 12.1)); let r0c = hash21(vec2<f32>(cid0, 15.7));' +
          'let c0 = vec3<f32>((cid0 + 0.5) * pitch + (r0a - 0.5) * 0.34, 1.34 + (r0b - 0.5) * 0.28, 4.58 + (r0c - 0.5) * 0.36);' +
          'let dp0 = p - c0; let dpSq0 = dot(dp0, dp0);' +
          'if (dpSq0 > 5.0625) { let dCull0 = sqrt(dpSq0) - 1.66; if (dCull0 < dTetra) { dTetra = dCull0; } continue; }' +
          'let tilt0 = select(0.18, 0.96, fract(cid0 * 0.5) > 0.25) + (r0b - 0.5) * 0.34;' +
          'let rot0 = rotY3(r0a * 6.283185 + cid0 * 2.094) * rotX3(tilt0) * rotZ3((r0c - 0.5) * 0.65);' +
          'let res0 = sampleBakedTetra(rot0 * dp0, unitSc);' +
          'if (res0.x < dTetra) { dTetra = res0.x; bakedAoBest = res0.y; }' +
        '}' +
      '}' +
      'if (p.y > -1.45 && p.y < 2.45 && p.z > 4.05 && p.z < 8.15) {' +
        'let midCell = floor((p.x + pitch * 0.5) / pitch);' +
        'for (var dx1: i32 = -1; dx1 <= 1; dx1 = dx1 + 1) {' +
          'let cid1 = midCell + f32(dx1);' +
          'let r1a = hash21(vec2<f32>(cid1, 1.7)); let r1b = hash21(vec2<f32>(cid1, 4.3)); let r1c = hash21(vec2<f32>(cid1, 6.9));' +
          'let c1 = vec3<f32>(cid1 * pitch + (r1a - 0.5) * 0.36, 0.32 + (r1b - 0.5) * 0.26, 6.02 + (r1c - 0.5) * 0.38);' +
          'let dp1 = p - c1; let dpSq1 = dot(dp1, dp1);' +
          'if (dpSq1 > 5.0625) { let dCull1 = sqrt(dpSq1) - 1.66; if (dCull1 < dTetra) { dTetra = dCull1; } continue; }' +
          'let tilt1 = select(0.22, 1.04, fract((cid1 + 1.0) * 0.5) > 0.25) + (r1b - 0.5) * 0.36;' +
          'let rot1 = rotY3(r1a * 6.283185 + cid1 * 2.094) * rotX3(tilt1) * rotZ3((r1c - 0.5) * 0.70);' +
          'let res1 = sampleBakedTetra(rot1 * dp1, unitSc);' +
          'if (res1.x < dTetra) { dTetra = res1.x; bakedAoBest = res1.y; }' +
        '}' +
      '}' +
      'if (p.y < 1.50 && p.z > 5.35 && p.z < 9.85) {' +
        'let botCell = floor((p.x + 0.25) / pitch);' +
        'for (var dx2: i32 = -1; dx2 <= 1; dx2 = dx2 + 1) {' +
          'let cid2 = botCell + f32(dx2);' +
          'let r2a = hash21(vec2<f32>(cid2, 19.3)); let r2b = hash21(vec2<f32>(cid2, 23.7)); let r2c = hash21(vec2<f32>(cid2, 29.1));' +
          'let c2 = vec3<f32>((cid2 + 0.25) * pitch + (r2a - 0.5) * 0.38, -0.66 + (r2b - 0.5) * 0.24, 7.48 + (r2c - 0.5) * 0.40);' +
          'let dp2 = p - c2; let dpSq2 = dot(dp2, dp2);' +
          'if (dpSq2 > 5.0625) { let dCull2 = sqrt(dpSq2) - 1.66; if (dCull2 < dTetra) { dTetra = dCull2; } continue; }' +
          'let tilt2 = select(0.16, 1.08, fract(cid2 * 0.5) > 0.25) + (r2b - 0.5) * 0.36;' +
          'let rot2 = rotY3(r2a * 6.283185 + cid2 * 2.094) * rotX3(tilt2) * rotZ3((r2c - 0.5) * 0.68);' +
          'let res2 = sampleBakedTetra(rot2 * dp2, unitSc);' +
          'if (res2.x < dTetra) { dTetra = res2.x; bakedAoBest = res2.y; }' +
        '}' +
      '}' +
      'var dRubble = 99.0;' +
      'if (p.y < 0.25 && p.z > 3.2 && p.z < 9.2) {' +
        'let rWave = ridgedFbm(p.xz * 2.2) * 0.34 + fbm(p.xz * 5.5) * 0.14;' +
        'dRubble = p.y - (-0.68 + (p.z - 3.5) * -0.11 + rWave);' +
      '}' +
      'if (dTetra < dWall && dTetra < dRubble) { *matId = 2.0 + clamp(1.0 - bakedAoBest, 0.0, 0.95); return dTetra; }' +
      'if (dRubble < dWall) { *matId = 3.0; return dRubble; }' +
      'return dWall;' +
    '}' +
    'fn calcBreakwaterNormal(p: vec3<f32>) -> vec3<f32> {' +
      'var m = 0.0; let e = 0.0025;' +
      'let k1 = vec3<f32>(1.0, -1.0, -1.0); let k2 = vec3<f32>(-1.0, -1.0, 1.0);' +
      'let k3 = vec3<f32>(-1.0, 1.0, -1.0); let k4 = vec3<f32>(1.0, 1.0, 1.0);' +
      'return normalize(k1 * mapBreakwaterScene(p + k1 * e, &m) + k2 * mapBreakwaterScene(p + k2 * e, &m) + k3 * mapBreakwaterScene(p + k3 * e, &m) + k4 * mapBreakwaterScene(p + k4 * e, &m));' +
    '}' +
    'fn calcBreakwaterAO(p: vec3<f32>, n: vec3<f32>, matId: f32) -> f32 {' +
      'var occ = select(0.0, fract(matId), matId >= 2.0) * 0.55; var sca = 1.0; var m = 0.0;' +
      'for (var i: i32 = 1; i <= 5; i = i + 1) {' +
        'let hr = 0.07 + 0.20 * f32(i);' +
        'occ = occ + max(0.0, hr - mapBreakwaterScene(p + n * hr, &m)) * sca * 0.98;' +
        'sca = sca * 0.65;' +
      '}' +
      'return clamp(1.0 - occ, 0.08, 1.0);' +
    '}' +
    'fn calcBreakwaterShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {' +
      'var res = 1.0; var t = 0.22; var m = 0.0;' +
      'for (var i: i32 = 0; i < 7; i = i + 1) {' +
        'let h = mapBreakwaterScene(ro + rd * t, &m);' +
        'res = min(res, 2.8 * h / t); t = t + clamp(h, 0.22, 0.90);' +
        'if (res < 0.10 || t > 5.2) { break; }' +
      '}' +
      'return clamp(0.42 + 0.58 * res, 0.42, 1.0);' +
    '}' +
    'fn gravelAggregateBw(uv: vec2<f32>) -> vec3<f32> {' +
      'let n = floor(uv); let f = fract(uv); var d1 = 8.0; var d2 = 8.0; var idBest = 0.0;' +
      'for (var j: i32 = -1; j <= 1; j = j + 1) {' +
        'for (var i: i32 = -1; i <= 1; i = i + 1) {' +
          'let g = vec2<f32>(f32(i), f32(j)); let c = n + g;' +
          'let rnd = hash21(c + vec2<f32>(3.7, 9.1));' +
          'let o = vec2<f32>(hash21(c + vec2<f32>(1.3, 5.7)), hash21(c + vec2<f32>(8.2, 2.4))) * 0.72 + 0.14;' +
          'let r = g + o - f; let d = dot(r, r);' +
          'if (d < d1) { d2 = d1; d1 = d; idBest = rnd; } else if (d < d2) { d2 = d; }' +
        '}' +
      '}' +
      'let r1 = sqrt(max(0.0, d1)); let edge = smoothstep(0.02, 0.16, sqrt(max(0.0, d2)) - r1);' +
      'return vec3<f32>(smoothstep(0.52, 0.08, r1) * edge, idBest, edge);' +
    '}' +
    '/*W_BW_FN_E*/' +
    /* ── SPOT 1, 2, 4 荒磯・沖磯・深海岬 共通岩礁SDF ── */
    '/*W_RISO_FN_S*/' +
    'fn getReefIsoSurfaceYCore(xz: vec2<f32>, highDetail: bool, isSpot2: bool, isSpot4: bool) -> f32 {' +
      'let xzp = select(xz, xz + vec2<f32>(1.15, 16.4), isSpot4);' +
      'if (xzp.y > 76.0 || xzp.x < -14.0) { return -4.5; }' +
      'let warp = vec2<f32>(fbm(xzp * 0.14 + vec2<f32>(1.4, 3.2)), fbm(xzp * 0.14 + vec2<f32>(5.1, 2.7))) - 0.5;' +
      'let w = xzp + warp * 1.35;' +
      'let edgeN = (fbm(w * 0.28 + vec2<f32>(2.3, 4.1)) - 0.5) * 1.85;' +
      'let mCenter = select(vec2<f32>(5.2, 14.5), vec2<f32>(4.6, 13.8), isSpot2);' +
      'let mVec = (w - mCenter) * vec2<f32>(0.115, 0.095);' +
      'let mAng = atan2(mVec.y, mVec.x);' +
      'let mJag = 0.96 + 0.18 * cos(mAng * 3.0 - 0.4) + 0.12 * sin(mAng * 4.0 + 1.1) + edgeN * 0.16;' +
      'let mainMask = smoothstep(mJag + 0.26, mJag - 0.14, length(mVec));' +
      'let cVec = (w - vec2<f32>(-0.9, 18.2)) * vec2<f32>(0.26, 0.30);' +
      'let chakaMask = smoothstep(1.05 + edgeN * 0.18, 0.45, length(cVec));' +
      'let wcArg = (w.x * 0.72 + (w.y - 25.5) * 0.68) * 1.15;' +
      'let wareChannel = exp(-(wcArg * wcArg));' +
      'let r1Center = select(vec2<f32>(10.2, 35.8), vec2<f32>(12.8, 39.2), isSpot2);' +
      'let r1 = (w - r1Center) * vec2<f32>(0.20, 0.29);' +
      'let ang1 = atan2(r1.y, r1.x);' +
      'let polyJag1 = 0.78 + 0.20 * cos(ang1 * 3.0 + 0.7) + 0.14 * sin(ang1 * 4.0 - 1.2) + edgeN * 0.16;' +
      'let rightReef = max(smoothstep(polyJag1 + 0.32, polyJag1 - 0.16, length(r1)), smoothstep(0.95 + edgeN * 0.15, 0.38, length((w - vec2<f32>(6.4, 33.4)) * vec2<f32>(0.32, 0.42))) * 0.80);' +
      'let aboveMask = clamp(max(max(mainMask, chakaMask * 0.62), rightReef) - wareChannel * 0.95, 0.0, 1.0);' +
      'if (aboveMask <= 0.001) { return -4.5; }' +
      'let vorBlock = voronoiRockBlock(vec2<f32>(w.x * 0.56 + w.y * 0.24, w.y * 0.52 - w.x * 0.26));' +
      'let facetTilt = (vorBlock.x - 0.5) * 0.42 + (vorBlock.z - 0.38) * 0.32;' +
      'let jointSeam = smoothstep(0.10, 0.0, vorBlock.y) * 0.40;' +
      'let fracture1 = ridgedFbm(vec2<f32>(w.x * 0.85 - w.y * 0.45, w.y * 0.92 + w.x * 0.38));' +
      'let jagDetail = select(0.5, ridgedFbm(w * 3.6 + vec2<f32>(1.9, 4.3)), highDetail);' +
      'let dipPlane = w.x * 0.16 - w.y * 0.14 + (vorBlock.x - 0.5) * 0.16;' +
      'let benchTier = (floor(dipPlane * 1.4) + smoothstep(0.84, 1.0, fract(dipPlane * 1.4))) / 1.4;' +
      'let rockTop = select(2.38, 2.82, isSpot4) + benchTier * 0.48 + facetTilt + (fracture1 - 0.45) * 0.48 + (jagDetail - 0.5) * 0.16 + rightReef * 0.95 - jointSeam;' +
      'let chakaTop = select(1.02, 1.62, isSpot4) + facetTilt * 0.35 + (fracture1 - 0.45) * 0.26 - jointSeam * 0.4;' +
      'return mix(-1.2, mix(rockTop, chakaTop, smoothstep(0.3, 0.8, chakaMask * (1.0 - mainMask * 0.85))), smoothstep(0.02, 0.34, aboveMask));' +
    '}' +
    'fn calcReefIsoNormal(xz: vec2<f32>, isSpot2: bool, isSpot4: bool) -> vec3<f32> {' +
      'let e = 0.04;' +
      'let hL = getReefIsoSurfaceYCore(xz - vec2<f32>(e, 0.0), true, isSpot2, isSpot4);' +
      'let hR = getReefIsoSurfaceYCore(xz + vec2<f32>(e, 0.0), true, isSpot2, isSpot4);' +
      'let hD = getReefIsoSurfaceYCore(xz - vec2<f32>(0.0, e), true, isSpot2, isSpot4);' +
      'let hU = getReefIsoSurfaceYCore(xz + vec2<f32>(0.0, e), true, isSpot2, isSpot4);' +
      'return normalize(vec3<f32>(hL - hR, 2.0 * e, hD - hU));' +
    '}' +
    '/*W_RISO_FN_E*/' +
    /* ── SPOT 4 深海岬 断崖地形 (死にコード松SDF完全削除済み) ── */
    '/*W_CAPE_FN_S*/' +
    'fn getCapeGroundY(xz: vec2<f32>) -> f32 {' +
      'let capeLine = -6.6 - (xz.y - 34.0) * 0.36 + sin(xz.y * 0.14) * 2.1;' +
      'let frontEdge = 29.5 + (xz.x + 13.0) * 0.72 + sin(xz.x * 0.35) * 2.4 + fbm(xz * 0.16) * 4.2;' +
      'let zFade = smoothstep(frontEdge - 10.5, frontEdge + 7.5, xz.y) * smoothstep(158.0, 96.0, xz.y);' +
      'let ridge = fbm(xz * 0.09 + vec2<f32>(1.4, 2.8)) * 6.5;' +
      'let jag1 = ridgedFbm(xz * 0.52 + vec2<f32>(3.1, 1.7)); let jag2 = ridgedFbm(xz * 1.25 - vec2<f32>(1.9, 4.2));' +
      'let stepShelf = floor((ridge + jag1 * 1.45) * 1.15) * 0.36;' +
      'return mix(-12.0, (ridge * 0.68 + (jag1 * 1.85 + jag2 * 0.85) * 0.62 + stepShelf) - (xz.x - capeLine) * 0.76 - 0.55, zFade);' +
    '}' +
    'fn mapCape3D(p: vec3<f32>) -> f32 {' +
      'if (p.x > 16.0 || p.z < 6.5 || p.z > 158.0 || p.y > 95.0) { return 3.4; }' +
      'return (p.y - getCapeGroundY(p.xz)) * 0.52;' +
    '}' +
    'fn calcCapeNormal3D(p: vec3<f32>) -> vec3<f32> {' +
      'let d0 = mapCape3D(p); let e = vec2<f32>(0.08, 0.0);' +
      'return normalize(vec3<f32>(mapCape3D(p + e.xyy) - d0, mapCape3D(p + e.yxy) - d0, mapCape3D(p + e.yyx) - d0));' +
    '}' +
    '/*W_CAPE_FN_E*/' +
    /* ── SPOT 3 沖合トローリング 船尾デッキSDF ── */
    '/*W_OFF_FN_S*/' +
    'fn mapOffshoreTrawlDeck3D(p_in: vec3<f32>, matId: ptr<function, f32>) -> f32 {' +
      '*matId = 1.0;' +
      'let p = vec3<f32>((p_in.x + 0.22) / 1.34 - 0.22, (p_in.y + 0.95) / 1.18 - 0.95, (p_in.z - 3.45) / 1.24 + 3.45);' +
      'let dBound = sdBox3(p - vec3<f32>(-0.15, -0.85, 2.8), vec3<f32>(4.2, 2.4, 2.9));' +
      'if (dBound > 0.25) { return dBound * 1.18; }' +
      'let q = p - vec3<f32>(-0.22, 0.0, 0.0); let symQ = vec3<f32>(abs(q.x), q.y, q.z);' +
      'let sternCamber = (q.x * q.x) * 0.018; let wallInnerX = 1.86 + clamp((q.y + 1.48) * 0.16, 0.0, 0.14);' +
      'let dTeak = max(abs(q.y + 1.46) - 0.05, max(abs(q.x) - 2.02, abs(q.z - 2.35) - 1.25));' +
      'let dStern = sdRoundBox3(q - vec3<f32>(0.0, -1.66 - sternCamber, 3.45), vec3<f32>(2.04, 0.70, 0.12), 0.028);' +
      'let dSide = sdRoundBox3(vec3<f32>(symQ.x, q.y, q.z) - vec3<f32>(wallInnerX + 0.11, -1.64, 2.35), vec3<f32>(0.12, 0.72, 1.24), 0.028);' +
      'let dCoamingS = sdRoundBox3(q - vec3<f32>(0.0, -0.945 - sternCamber, 3.45), vec3<f32>(2.03, 0.028, 0.130), 0.012);' +
      'let dCoamingL = sdRoundBox3(vec3<f32>(symQ.x, q.y, q.z) - vec3<f32>(wallInnerX + 0.11, -0.905, 2.35), vec3<f32>(0.130, 0.028, 1.24), 0.012);' +
      'let dRailPipeS = sdCapsule3(q, vec3<f32>(-1.85, -0.84 - sternCamber, 3.45), vec3<f32>(1.85, -0.84 - sternCamber, 3.45), 0.012, 0.012);' +
      'let dRailPost = sdCylY3(vec3<f32>(abs(q.x) - 1.82, q.y + 0.89 + sternCamber, q.z - 3.45), 0.011, 0.055);' +
      'var dBest = min(min(dTeak, dStern), min(dSide, min(dCoamingS, dCoamingL)));' +
      'if (dTeak <= dBest + 0.001) { *matId = 2.0; }' +
      'if (dCoamingS < 0.01 || dCoamingL < 0.01) { *matId = 3.0; }' +
      'let dCooler = sdRoundBox3(q - vec3<f32>(1.16, -1.25, 2.95), vec3<f32>(0.28, 0.15, 0.18), 0.018);' +
      'if (dCooler < dBest) { dBest = dCooler; *matId = 4.0; }' +
      'let dOutMain = sdCapsule3(symQ, vec3<f32>(1.74, -0.90, 3.32), vec3<f32>(2.68, 0.34, 3.74), 0.020, 0.0045);' +
      'let dMetal = min(min(dRailPipeS, dRailPost), dOutMain);' +
      'if (dMetal < dBest) { dBest = dMetal; *matId = 5.0; }' +
      'return dBest;' +
    '}' +
    'fn calcOffshoreDeckNormal3D(p: vec3<f32>) -> vec3<f32> {' +
      'var m = 0.0; let d0 = mapOffshoreTrawlDeck3D(p, &m); let e = vec2<f32>(0.005, 0.0);' +
      'return normalize(vec3<f32>(mapOffshoreTrawlDeck3D(p + e.xyy, &m) - d0, mapOffshoreTrawlDeck3D(p + e.yxy, &m) - d0, mapOffshoreTrawlDeck3D(p + e.yyx, &m) - d0));' +
    '}' +
    '/*W_OFF_FN_E*/' +
    /* ── SPOT 5 渓流・清流池 (死にコード sdAquaticCluster3D 完全削除済み) ── */
    '/*W_BROOK_FN_S*/' +
    'fn pondShoreZ(x: f32) -> f32 {' +
      'let cA = (x + 3.8) * 0.35; let cB = (x - 4.2) * 0.32;' +
      'let cove = exp(-(cA * cA)) * -1.4 + exp(-(cB * cB)) * -1.1;' +
      'return 7.6 + sin(x * 0.24 + 0.4) * 0.38 + cos(x * 0.52) * 0.16 + cove;' +
    '}' +
    'fn pondFarBankZ(x: f32) -> f32 {' +
      'let cpA = (x - 5.5) * 0.16; let cpB = (x + 8.5) * 0.14;' +
      'let cape = exp(-(cpA * cpA)) * -6.5 + exp(-(cpB * cpB)) * -4.8;' +
      'return 52.0 - (x * x) * 0.022 + sin(x * 0.11 + 0.6) * 2.8 + cape;' +
    '}' +
    'fn getPondBedY(xz: vec2<f32>) -> f32 {' +
      'let sz = pondShoreZ(xz.x); let fz = pondFarBankZ(xz.x);' +
      'let n1 = fbm(xz * 0.24 + vec2<f32>(1.7, 3.1)); let n2 = ridgedFbm(xz * 0.58 - vec2<f32>(2.4, 1.8));' +
      'let grassEdge = smoothstep(sz + 0.55, sz - 0.30, xz.y) * (0.22 + n1 * 0.14);' +
      'let bankSlope = smoothstep(sz - 0.30, sz - 1.80, xz.y) * (0.42 + n2 * 0.16);' +
      'let farBank = smoothstep(fz - 1.6, fz + 3.4, xz.y) * (1.85 + n2 * 1.25);' +
      'let edgeDist = min(max(0.0, xz.y - sz), max(0.0, fz - xz.y));' +
      'let basin = -smoothstep(0.0, 7.2, edgeDist) * (1.75 + n1 * 0.35);' +
      'let mtnRise = smoothstep(fz + 12.0, fz + 110.0, xz.y) * (12.0 + n2 * 8.0 + fbm(xz * 0.02) * 14.0);' +
      'return basin + grassEdge + bankSlope + farBank * 0.42 + mtnRise;' +
    '}' +
    'fn mapBrookPondScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {' +
      '*matId = 1.0;' +
      'var dBest = (p.y - getPondBedY(p.xz)) * 0.48;' +
      'let sz = pondShoreZ(p.x); let fz = pondFarBankZ(p.x);' +
      'if (p.z < sz - 0.32 && p.y > 0.04) { *matId = 2.0; }' +
      'else if (p.z >= fz - 1.6 && p.y > 0.02) { *matId = 4.0; }' +
      'if (p.z > 30.0 && p.z < 48.0 && p.y > -0.2 && p.y < 8.5) {' +
        'let q1 = p - vec3<f32>(-8.2, 1.8, 37.5);' +
        'let dH1 = sdBox3(q1, vec3<f32>(3.4, 1.8, 2.5));' +
        'let dR1 = max(abs(q1.x) - 4.2, max(abs(q1.z) - 3.2, max(1.6 - q1.y, q1.y - (3.8 - abs(q1.x) * 0.42))));' +
        'if (dH1 < dBest) { dBest = dH1; *matId = 6.0; }' +
        'if (dR1 < dBest) { dBest = dR1; *matId = 7.0; }' +
        'let q2 = p - vec3<f32>(8.2, 1.9, 40.5);' +
        'let dH2 = sdBox3(q2, vec3<f32>(4.2, 1.9, 2.7));' +
        'let dR2 = max(abs(q2.x) - 5.0, max(abs(q2.z) - 3.4, max(1.7 - q2.y, q2.y - (4.2 - abs(q2.x) * 0.36))));' +
        'if (dH2 < dBest) { dBest = dH2; *matId = 6.0; }' +
        'if (dR2 < dBest) { dBest = dR2; *matId = 7.0; }' +
      '}' +
      'return dBest;' +
    '}' +
    'fn calcBrookPondNormal(p: vec3<f32>) -> vec3<f32> {' +
      'var m = 0.0; let e = 0.025;' +
      'return normalize(vec3<f32>(mapBrookPondScene(p + vec3<f32>(e, 0.0, 0.0), &m) - mapBrookPondScene(p - vec3<f32>(e, 0.0, 0.0), &m), 2.0 * e, mapBrookPondScene(p + vec3<f32>(0.0, 0.0, e), &m) - mapBrookPondScene(p - vec3<f32>(0.0, 0.0, e), &m)));' +
    '}' +
    '/*W_BROOK_FN_E*/' +
    /* ── SPOT 6 山間秘湯・入江桟橋 SDF ── */
    '/*W_BAY_FN_S*/' +
    'fn warpedRockNoiseBay(p: vec3<f32>) -> f32 {' +
      'return fbm(p.xz * 0.55 + p.y * 0.42) * 0.62 + ridgedFbm(p.xz * 1.15 - p.y * 0.78) * 0.38;' +
    '}' +
    'fn sdBananaRock3D(p_in: vec3<f32>) -> f32 {' +
      'let rockH = 16.4; let p = p_in - vec3<f32>(18.2, -0.35, 36.5);' +
      'if (abs(p.x) > 19.5 || abs(p.z) > 14.0 || p.y < -1.0 || p.y > rockH + 2.5) { return 9.0; }' +
      'let hNorm = clamp(p.y / max(1.0, rockH), 0.0, 1.0);' +
      'let arcCurve = (1.0 - cos(hNorm * 1.72)) * 0.68 + pow(hNorm, 2.05) * 0.42;' +
      'let bendX = -arcCurve * (rockH * 0.72) + sin(hNorm * 3.14159) * (rockH * 0.08);' +
      'let q = vec3<f32>(p.x - bendX, p.y, p.z);' +
      'let midBelly = sin(pow(hNorm, 0.78) * 3.14159);' +
      'let rx = (0.14 + (1.35 + 1.85 * midBelly) * smoothstep(1.0, 0.84, hNorm) + smoothstep(0.24, 0.0, hNorm) * 1.45) * (rockH / 9.8);' +
      'let rz = rx * 0.82;' +
      'let d = max((length(vec2<f32>(q.x / max(0.08, rx), q.z / max(0.08, rz))) - 1.0) * min(rx, rz), max(-p.y - 0.5, p.y - rockH));' +
      'return d - warpedRockNoiseBay(p * 1.45) * (0.58 * (1.0 - hNorm * 0.62));' +
    '}' +
    'fn mapBayScene3D(p_in: vec3<f32>, matId: ptr<function, f32>) -> f32 {' +
      '*matId = 1.0; var dBest = 99.0;' +
      'if (p_in.x > -14.5 && p_in.x < 3.6 && p_in.z > -3.6 && p_in.z < 5.2) {' +
        'let dMainDeck = sdRoundBox3(p_in - vec3<f32>(0.0, 1.98, -0.47), vec3<f32>(2.85, 0.095, 2.48), 0.012);' +
        'let dPile = sdCylY3(vec3<f32>(abs(p_in.x) - 2.68, p_in.y - 0.92, p_in.z - 1.80), 0.135, 1.52);' +
        'if (dMainDeck < dBest) { dBest = dMainDeck; *matId = 8.0; }' +
        'if (dPile < dBest) { dBest = dPile; *matId = 9.0; }' +
      '}' +
      'let dBanana = sdBananaRock3D(p_in);' +
      'if (dBanana < dBest) { dBest = dBanana; *matId = 10.0; }' +
      'let dPier = sdBox3(p_in - vec3<f32>(-8.6, 1.32, 16.5), vec3<f32>(1.55, 0.18, 12.2));' +
      'if (dPier < dBest) { dBest = dPier; *matId = 2.0; }' +
      'let dHut = sdBox3(p_in - vec3<f32>(-9.5, 2.65, 6.2), vec3<f32>(2.4, 2.1, 2.2));' +
      'if (dHut < dBest) { dBest = dHut; *matId = 3.0; }' +
      'let dHutLan = length(p_in - vec3<f32>(-6.7, 3.85, 4.4)) - 0.18;' +
      'if (dHutLan < dBest) { dBest = dHutLan; *matId = 7.0; }' +
      'let bobY = sin(u.u_time * 1.45) * 0.025 * (0.3 + u.u_waveAmp);' +
      'let dBoat = sdRoundBox3(p_in - vec3<f32>(-5.2, 0.22 + bobY, 15.8), vec3<f32>(0.95, 0.28, 2.4), 0.12);' +
      'if (dBoat < dBest) { dBest = dBoat; *matId = 8.0; }' +
      'return dBest;' +
    '}' +
    'fn calcBayNormal3D(p: vec3<f32>) -> vec3<f32> {' +
      'var m = 0.0; let d0 = mapBayScene3D(p, &m); let e = vec2<f32>(0.025, 0.0);' +
      'return normalize(vec3<f32>(mapBayScene3D(p + e.xyy, &m) - d0, mapBayScene3D(p + e.yxy, &m) - d0, mapBayScene3D(p + e.yyx, &m) - d0));' +
    '}' +
    '/*W_BAY_FN_E*/' +
    /* ── SPOT 7 灼熱マグマ火口湖 SDF ── */
    '/*W_MAGMA_FN_S*/' +
    'fn getCalderaY(xz: vec2<f32>) -> f32 {' +
      'let rad = length(vec2<f32>(xz.x * 0.036, (xz.y - 34.0) * 0.030));' +
      'let rimMask = smoothstep(0.68, 1.32, rad);' +
      'if (rimMask <= 0.001) { return -2.5; }' +
      'let blk = voronoiRockBlock(xz * 0.14 + vec2<f32>(2.1, 4.3));' +
      'let strata = floor((rad * 4.5 + blk.x * 1.4)) / 4.5;' +
      'return mix(-2.5, 4.2 + rimMask * (16.5 + strata * 11.5) + (blk.z - 0.35) * 4.2 - smoothstep(0.12, 0.0, blk.y) * 1.8, rimMask);' +
    '}' +
    'fn sdMagmaLedge3D(p: vec3<f32>) -> f32 {' +
      'if (p.z < -2.0 || p.z > 46.0 || p.y < -1.2 || p.y > 8.5 || abs(p.x) > 22.0) { return 9.0; }' +
      'let blk = voronoiRockBlock(p.xz * 0.62 + vec2<f32>(1.7, 3.3));' +
      'let crag = ridgedFbm(p.xz * 1.35 + p.y * 0.65) * 0.32 + (blk.z - 0.35) * 0.36 - smoothstep(0.11, 0.0, blk.y) * 0.22;' +
      'let dFoot = min(sdRoundBox3(p - vec3<f32>(0.0, 0.55, 1.2), vec3<f32>(12.0, 1.25, 2.65), 0.28) - crag, sdRoundBox3(p - vec3<f32>(0.4, 0.15, 4.1), vec3<f32>(10.5, 0.85, 1.35), 0.24) - crag);' +
      'let dIsland = (length((p - vec3<f32>(-8.6, 0.45, 19.5)) / vec3<f32>(3.8, 1.85, 2.6)) - 1.0) * 1.85 - crag * 1.25;' +
      'let dSpire1 = (length((p - vec3<f32>(11.8, 1.4, 28.5)) / vec3<f32>(2.4, 4.6, 2.2)) - 1.0) * 2.2 - crag * 1.4;' +
      'let dSpire2 = (length((p - vec3<f32>(-12.5, 1.8, 36.0)) / vec3<f32>(2.8, 5.4, 2.5)) - 1.0) * 2.4 - crag * 1.4;' +
      'return min(min(dFoot, dIsland), min(dSpire1, dSpire2)) * 0.68;' +
    '}' +
    'fn calcMagmaLedgeNormal3D(p: vec3<f32>) -> vec3<f32> {' +
      'let e = vec2<f32>(0.035, 0.0); let d0 = sdMagmaLedge3D(p);' +
      'return normalize(vec3<f32>(sdMagmaLedge3D(p + e.xyy) - d0, sdMagmaLedge3D(p + e.yxy) - d0, sdMagmaLedge3D(p + e.yyx) - d0));' +
    '}' +
    '/*W_MAGMA_FN_E*/' +
    /* ── SPOT 8 秘境渓谷・深淵急流 (デバッグ目安棒完全削除済み) ── */
    '/*W_ABYSS_FN_S*/' +
    'fn abyssCenterX(z: f32) -> f32 {' +
      'return -0.8 + sin(z * 0.08) * 1.6;' +
    '}' +
    'fn getAbyssBedY(xz: vec2<f32>) -> f32 {' +
      'let cx = abyssCenterX(xz.y); let dx = abs(xz.x - cx);' +
      'let n1 = fbm(xz * 0.18 + vec2<f32>(2.1, 4.3)); let n2 = ridgedFbm(xz * 0.48 - vec2<f32>(1.7, 3.2));' +
      'let channelW = 6.8 + sin(xz.y * 0.09) * 1.4 + n1 * 1.8;' +
      'let deepTrough = -smoothstep(channelW, 1.2, dx) * (2.6 + n1 * 0.5);' +
      'let sideGorge = smoothstep(channelW - 1.2, channelW + 12.0, dx) * (4.4 + n2 * 3.6);' +
      'let farCliff = smoothstep(32.0, 115.0, xz.y) * smoothstep(166.0, 96.0, xz.y) * (clamp((dx - 3.0) * 0.28, 0.0, 9.5) + n2 * 5.2);' +
      'return deepTrough + sideGorge + farCliff;' +
    '}' +
    'fn sdRiverBoulder(p: vec3<f32>, c: vec3<f32>, r: vec3<f32>, seed: f32) -> f32 {' +
      'let q = (p - c) / r; let lq = length(q);' +
      'if (lq > 1.55) { return (lq - 1.2) * min(r.x, min(r.y, r.z)); }' +
      'return (lq - 1.0 - fbm(p.xz * 0.45 + seed) * 0.22) * min(r.x, min(r.y, r.z)) * 0.74;' +
    '}' +
    'fn mapRocksOnly(p: vec3<f32>) -> f32 {' +
      'var dMin = 99.0;' +
      'dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(-5.2, 0.35, 16.2), vec3<f32>(2.8, 1.6, 2.4), 1.3));' +
      'dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(6.8, 0.82, 22.2), vec3<f32>(3.6, 2.2, 2.9), 3.7));' +
      'dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(-3.4, 0.92, 34.5), vec3<f32>(3.9, 2.4, 3.2), 7.1));' +
      'return dMin;' +
    '}' +
    'fn mapAbyssScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {' +
      '*matId = select(1.0, 2.0, p.y > 0.35);' +
      'var dBest = (p.y - getAbyssBedY(p.xz)) * 0.54;' +
      'let dBoulders = mapRocksOnly(p);' +
      'if (dBoulders < dBest) { dBest = dBoulders; *matId = 3.0; }' +
      'return dBest;' +
    '}' +
    'fn calcAbyssNormal(p: vec3<f32>) -> vec3<f32> {' +
      'var m = 0.0; let d0 = mapAbyssScene(p, &m); let e = vec2<f32>(0.036, 0.0);' +
      'return normalize(vec3<f32>(mapAbyssScene(p + e.xyy, &m) - d0, 0.036, mapAbyssScene(p + e.yyx, &m) - d0));' +
    '}' +
    '/*W_ABYSS_FN_E*/' +
    /* ── SPOT 9 遠浅サーフ・砂浜 (512x512 u_bakeTex 連携) ── */
    '/*W_SURF_FN_S*/' +
    'fn sampleShoreBake(xz: vec2<f32>) -> vec4<f32> {' +
      'let bUv = clamp(vec2<f32>((xz.x + 35.0) / 70.0, (xz.y + 10.0) / 70.0), vec2<f32>(0.0), vec2<f32>(1.0));' +
      'let bRaw = textureSampleLevel(u_bakeTex, u_linSamp, bUv, 0.0);' +
      'return vec4<f32>((bRaw.r - 0.5) * 20.0, bRaw.g * 2.0 - 1.0, bRaw.b * 2.0 - 1.0, bRaw.a);' +
    '}' +
    'fn getSurfBedY(xz: vec2<f32>) -> f32 {' +
      'let bake = sampleShoreBake(xz);' +
      'let upDist = -bake.x + (fbm(xz * 0.12) - 0.5) * 0.36;' +
      'let beachSlope = max(0.0, upDist) * 0.072 + smoothstep(1.2, 6.5, upDist) * 0.28;' +
      'let seaSlope = max(0.0, -upDist) * 0.052;' +
      'let sandBar = sin(max(0.0, -upDist) * 0.32 + sin(xz.x * 0.12) * 0.8) * 0.11 * smoothstep(0.0, 3.0, -upDist);' +
      'return beachSlope - seaSlope - sandBar;' +
    '}' +
    'fn sdSurfRightRock(p: vec3<f32>) -> f32 {' +
      'let dBound = sdBox3(p - vec3<f32>(28.2, 2.2, 13.5), vec3<f32>(18.5, 4.8, 9.2));' +
      'if (dBound > 0.75) { return dBound; }' +
      'let edgeX = 11.8 + smoothstep(5.8, 13.5, p.z) * 2.6 + sin(p.z * 0.34 - 0.8) * 0.85;' +
      'let ridgeR = ridgedFbm(vec2<f32>(p.x * 0.24 - p.z * 0.14, p.z * 0.22 + p.x * 0.10));' +
      'let dCliff = max((edgeX - p.x) + p.y * 0.44 - ridgeR * 1.15, p.y - (smoothstep(-0.6, 5.2, p.x - edgeX) * 4.2 + ridgeR * 1.15));' +
      'return max(dCliff, max(5.6 - p.z, p.z - 22.0)) * 0.55;' +
    '}' +
    'fn calcSurfRightRockNormal(p: vec3<f32>) -> vec3<f32> {' +
      'let e = vec2<f32>(0.045, 0.0); let d0 = sdSurfRightRock(p);' +
      'return normalize(vec3<f32>(sdSurfRightRock(p + e.xyy) - d0, sdSurfRightRock(p + e.yxy) - d0, sdSurfRightRock(p + e.yyx) - d0));' +
    '}' +
    '/*W_SURF_FN_E*/' +
    /* ── SPOT 10 高原カルデラ湖・砂浜 (世界方位角円筒投影 + rDirL反射) ── */
    '/*W_LSURF_FN_S*/' +
    'fn getLakeShoreZ(x: f32) -> f32 {' +
      'let lcA = (x + 11.5) * 0.17; let rcA = (x - 12.8) * 0.15; let cbA = x * 0.14;' +
      'let leftCape = exp(-(lcA * lcA)) * 5.8;' +
      'let rightCape = exp(-(rcA * rcA)) * 4.4;' +
      'return 9.4 + sin(x * 0.16 + 0.3) * 0.42 + leftCape + rightCape - exp(-(cbA * cbA)) * 0.65;' +
    '}' +
    'fn evalLakeMtnFarH(az: f32) -> f32 {' +
      'let x = az * 2.15;' +
      'return (0.058 + ridgedFbm(vec2<f32>(x * 0.82 + 1.4, 1.15)) * 0.145 + ridgedFbm(vec2<f32>(x * 1.95 + 3.7, 2.35)) * 0.052 + fbm(vec2<f32>(x * 0.42 + 0.6, 0.9)) * 0.068) * (1.0 - exp(-x * x * 0.55) * 0.22) * 0.88;' +
    '}' +
    'fn evalLakeMtnNearH(az: f32) -> f32 {' +
      'let x = az * 2.15;' +
      'return 0.034 + fbm(vec2<f32>(x * 1.08 + 5.2, 3.1)) * 0.072 + ridgedFbm(vec2<f32>(x * 2.55 + 2.1, 4.4)) * 0.036 + smoothstep(0.22, 1.85, abs(x)) * 0.046;' +
    '}' +
    'fn evalLakeMountain(az: f32, el: f32, sunDir: vec3<f32>, horSky: vec3<f32>, badSky: f32, lsLit: f32, isSpringS: bool, isAutumnS: bool, isWinterS: bool) -> vec4<f32> {' +
      'let shoreRy = -0.0085 + sin(az * 2.9 + 0.6) * 0.0006;' +
      'let farH = evalLakeMtnFarH(az); let nearH = evalLakeMtnNearH(az);' +
      'let maxH = max(farH, nearH); let hitMax = smoothstep(maxH + 0.003, maxH - 0.003, el);' +
      'if (hitMax <= 0.001 || el < shoreRy - 0.002) { return vec4<f32>(0.0); }' +
      'let rayleighTint = mix(vec3<f32>(0.38, 0.56, 0.80) * lsLit, horSky * 0.92, 0.62);' +
      'var outCol = horSky * 0.92;' +
      'if (el < farH + 0.003) {' +
        'let elevF = clamp((el - shoreRy) / max(0.035, farH - shoreRy), 0.0, 1.0);' +
        'let cliffTexF = fbm(vec2<f32>(az * 22.0, elevF * 42.0));' +
        'var colF = mix(vec3<f32>(0.18, 0.29, 0.28), vec3<f32>(0.42, 0.45, 0.50), smoothstep(0.42, 0.85, elevF)) * (0.82 + 0.36 * cliffTexF);' +
        'let snowLineF = select(select(0.76, 0.58, isSpringS), 0.38, isWinterS);' +
        'colF = mix(colF, vec3<f32>(0.96, 0.98, 1.0), smoothstep(snowLineF, snowLineF + 0.18, elevF + (cliffTexF - 0.45) * 0.22));' +
        'outCol = mix(colF * lsLit, rayleighTint, clamp(0.32 + badSky * 0.28, 0.0, 0.92));' +
      '}' +
      'let hitNear = smoothstep(nearH + 0.003, nearH - 0.003, el);' +
      'if (hitNear > 0.001) {' +
        'let elevN = clamp((el - shoreRy) / max(0.025, nearH - shoreRy), 0.0, 1.0);' +
        'let crown = fbm(vec2<f32>(az * 36.0, elevN * 48.0));' +
        'var colN = mix(vec3<f32>(0.085, 0.175, 0.125), vec3<f32>(0.185, 0.345, 0.195), crown);' +
        'if (isSpringS) { colN = mix(colN, vec3<f32>(0.88, 0.64, 0.74), smoothstep(0.56, 0.82, crown) * 0.48); }' +
        'else if (isAutumnS) { colN = mix(colN, mix(vec3<f32>(0.64, 0.20, 0.06), vec3<f32>(0.82, 0.48, 0.10), crown), 0.76); }' +
        'else if (isWinterS) { colN = mix(colN, vec3<f32>(0.94, 0.97, 1.0), smoothstep(0.24, 0.70, elevN) * 0.82); }' +
        'if (abs(az - 0.084) < 0.006 && el > shoreRy + 0.001 && el < shoreRy + 0.005) {' +
          'colN = select(vec3<f32>(0.24, 0.16, 0.10), vec3<f32>(1.0, 0.78, 0.32) * 2.8, u.u_timeMode > 1.5);' +
        '}' +
        'outCol = mix(outCol, mix(colN * lsLit, rayleighTint, clamp(0.18 + badSky * 0.28, 0.0, 0.94)), hitNear);' +
      '}' +
      'return vec4<f32>(outCol, hitMax * smoothstep(shoreRy - 0.0008, shoreRy + 0.0005, el));' +
    '}' +
    '/*W_LSURF_FN_E*/' +
    '@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {' +
      'let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));' +
      'let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);' +
      'let sp = vec2<f32>((uv.x * 2.0 - 1.0) * aspWorld, uv.y * 2.0 - 1.0);' +
      // 全SPOTで樽型歪み0.0（線形ピンホール投影：Three.jsと1px完全一致）
      'let fovScale = u.u_camPosFov.w;' +
      'let camPanYaw = u.u_camAim.x;' +
      'let basePitch = u.u_camAim.y;' +
      'let ori = u.u_camPosFov.xyz;' +
      'let rawDir = normalize(vec3<f32>(sp.x * fovScale, sp.y * fovScale + basePitch, 1.0));' +
      'let cyPan = cos(camPanYaw); let syPan = sin(camPanYaw);' +
      'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));' +
      'let sunDir = u.u_sunDirInt.xyz;' +
      'let sunCol = u.u_sunColor.rgb;' +
      'let nightMoonMul = u.u_sunColor.w;' +
      'let badSky = u.u_skyZenith.w;' +
      'let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);' +
      'let hlAim = u.u_hlWorld.xyz;' +
      'let hlPower = u.u_hlWorld.w;' +
      'let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;' +
      'let azRad = atan2(dir.x, max(1e-4, dir.z));' +
      'let wSpX = azRad * 2.15;' +
      'var col = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
      'let horSky = getUnifiedSky(normalize(vec3<f32>(dir.x, 0.002, dir.z)), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
      'var solidHitDist = 1550.0;' +
      'let baseDeepWater = u.u_waterDeep.rgb;' +
      'let baseSssCol = u.u_waterSssPost.rgb;' +
      'var deepWater = baseDeepWater;' +
      'var sssCol = baseSssCol;' +
      'let isSummerS = (u.u_envLut[0].w > 0.5);' +
      'var n = vec3<f32>(0.0, 1.0, 0.0); var waveH = u.u_waterDeep.w; var fresnel = 0.0; var refl = horSky;' +
      /* ── Phase 1: SPOT 0 固有遠景・防波堤・テトラ・灯台・貨物船・3面飛沫 ── */
      '/*W_BW_MAIN_S*/' +
      'let sinAz = u.u_spotParams[0].x; let cosAz = u.u_spotParams[0].y;' +
      'let lhX = -0.165; let lhActive = clamp(select(0.0, 1.0, u.u_timeMode > 1.5) + badSky * 0.65, 0.0, 1.0);' +
      'if (dir.y >= -0.005 && dir.y < 0.34 && wSpX > -0.45 && wSpX < 4.50) {' +
        'let pxCover = max(0.00085, 1.35 / max(u.u_res.y, 1.0));' +
        'let mtnX = wSpX * 2.6 + 1.0;' +
        'let mtnFade = smoothstep(-0.45, -0.16, wSpX) * (1.0 - smoothstep(2.40, 4.50, wSpX));' +
        'let farRidge = fbm(vec2<f32>(mtnX * 1.15 + 3.2, 1.8)) * 0.62 + ridgedFbm(vec2<f32>(mtnX * 2.2, 4.4)) * 0.38;' +
        'let farMtnH = (0.015 + farRidge * 0.040) * mtnFade;' +
        'if (dir.y < farMtnH) {' +
          'var fCol = mix(vec3<f32>(0.26, 0.35, 0.48), vec3<f32>(0.18, 0.26, 0.38), clamp((farMtnH - dir.y) / max(0.002, farMtnH), 0.0, 1.0));' +
          'if (u.u_timeMode > 2.5) { fCol = fCol * 0.14 * nightMoonMul; }' +
          'col = mix(fCol, horSky * 0.97, clamp(0.74 + badSky * 0.22 + u.u_weatherA.z * 0.22, 0.68, 0.99));' +
        '}' +
        'let mtnRidge = fbm(vec2<f32>(mtnX * 1.45, 2.4)) * 0.65 + ridgedFbm(vec2<f32>(mtnX * 2.8, 5.1)) * 0.35;' +
        'let mtnH = (0.009 + mtnRidge * 0.028) * mtnFade;' +
        'if (dir.y < mtnH) {' +
          'let ridgeShade = 0.72 + 0.28 * fbm(vec2<f32>(mtnX * 9.0, dir.y * 160.0)) + 0.18 * max(sunDir.x, 0.0);' +
          'var mtnCol = mix(vec3<f32>(0.19, 0.28, 0.36), vec3<f32>(0.12, 0.19, 0.26), clamp((mtnH - dir.y) / max(0.002, mtnH), 0.0, 1.0)) * ridgeShade;' +
          'if (u.u_timeMode > 2.5) { mtnCol = mtnCol * 0.16 * nightMoonMul; }' +
          'col = mix(mtnCol, horSky * 0.96, clamp(0.58 + badSky * 0.28 + u.u_weatherA.z * 0.32, 0.50, 0.98));' +
        '}' +
        'let towerDx = wSpX - 0.015;' +
        'let towerTier = select(select(select(0.042, 0.034, dir.y > 0.115), 0.024, dir.y > 0.195), 0.0032, dir.y > 0.268);' +
        'let crownSlant = 0.268 + towerDx * 0.44;' +
        'let inTowerBody = (abs(towerDx) < towerTier && dir.y >= -0.003 && dir.y < crownSlant);' +
        'let inSpire = (abs(towerDx) < max(0.0022, pxCover * 1.6) && dir.y >= crownSlant && dir.y < 0.312);' +
        'let inTower = (inTowerBody || inSpire);' +
        'let citySeed = floor((wSpX + 0.14) * 60.0);' +
        'let cityH = 0.020 + hash21(vec2<f32>(citySeed, 3.1)) * 0.044;' +
        'let cityMask = (wSpX > -0.14 && wSpX < 0.42 && dir.y >= -0.003 && dir.y < cityH && fract((wSpX + 0.14) * 60.0) < 0.88);' +
        'if (inTower || cityMask) {' +
          'let floorGrid = fract(dir.y * 210.0);' +
          'let winBand = smoothstep(0.20, 0.70, floorGrid) * smoothstep(0.15, 0.85, fract(wSpX * 240.0));' +
          'let mullion = smoothstep(0.20, 0.04, abs(fract(wSpX * 120.0) - 0.5));' +
          'let facetLit = smoothstep(-towerTier * 0.4, towerTier * 0.85, towerDx);' +
          'let skyUpRefl = getUnifiedSky(normalize(vec3<f32>(towerDx * 12.0, 0.28, -0.9)), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
          'var bldCol = mix(vec3<f32>(0.16, 0.22, 0.31), mix(vec3<f32>(0.12, 0.22, 0.36), skyUpRefl * 0.90 + vec3<f32>(0.16), 0.65), facetLit * 0.68 + winBand * 0.32);' +
          'bldCol = mix(bldCol, vec3<f32>(0.11, 0.15, 0.21), mullion * 0.58);' +
          'if (inSpire) { bldCol = vec3<f32>(0.84, 0.87, 0.92); }' +
          'if (dir.y < 0.0065) { bldCol = vec3<f32>(0.11, 0.14, 0.18); }' +
          'if (u.u_timeMode > 1.5) {' +
            'let floorRow = floor(dir.y * 210.0);' +
            'let roomLit = step(0.26, hash21(vec2<f32>(floor(wSpX * 230.0), floorRow))) * step(0.44, hash21(vec2<f32>(floorRow, select(citySeed, 7.7, inTower)))) * winBand;' +
            'bldCol = bldCol * select(0.52, 0.13 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.86, 0.56) * roomLit * 1.05;' +
            'if (inTower && dir.y > 0.265 && sin(u.u_time * 3.8) > 0.15) { bldCol = vec3<f32>(1.0, 0.16, 0.12) * 2.6; }' +
          '}' +
          'let atmBlue = select(vec3<f32>(0.34, 0.54, 0.78), vec3<f32>(0.015, 0.028, 0.055) * nightMoonMul, u.u_timeMode > 2.5);' +
          'col = mix(bldCol, mix(atmBlue, horSky * 0.68, 0.35 + badSky * 0.45), clamp(select(0.08, 0.03, inTower) + badSky * 0.42 + u.u_weatherA.z * 0.62, 0.03, 0.96));' +
        '}' +
        'if (wSpX > -0.15 && wSpX < 0.42 && dir.y >= -0.003 && dir.y < 0.015) {' +
          'let whSeed = floor((wSpX + 0.15) * 44.0);' +
          'let whH = 0.007 + hash21(vec2<f32>(whSeed, 8.4)) * 0.007;' +
          'let inSeawall = (dir.y < 0.0038);' +
          'let inWarehouse = (dir.y >= 0.0038 && dir.y < whH && fract((wSpX + 0.15) * 44.0) < 0.82);' +
          'if (inSeawall || inWarehouse) {' +
            'var portCol = select(vec3<f32>(0.44, 0.49, 0.55), vec3<f32>(0.68, 0.71, 0.74), inSeawall);' +
            'if (u.u_timeMode > 1.5) {' +
              'let portLamp = smoothstep(0.18, 0.0, abs(fract(wSpX * 52.0) - 0.5)) * step(abs(dir.y - 0.0044), 0.0009);' +
              'portCol = portCol * select(0.55, 0.15 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.86, 0.54) * portLamp * 1.4;' +
            '}' +
            'col = mix(portCol, horSky * 0.78, clamp(0.18 + badSky * 0.45 + u.u_weatherA.z * 0.60, 0.12, 0.96));' +
          '}' +
        '}' +
        'if (wSpX > 0.06 && wSpX < 4.50 && dir.y >= -0.004 && dir.y < 0.082) {' +
          'let spanU = clamp((wSpX - 0.22) / 0.62, 0.0, 1.0);' +
          'let mainSpan = sin(spanU * 3.14159265);' +
          'let trussEnv = mainSpan * (0.72 + 0.28 * abs(sin(spanU * 3.14159265 * 3.0)));' +
          'let deckY = 0.021 + mainSpan * 0.0085; let trussTopY = deckY + trussEnv * 0.022;' +
          'let pierCell = fract((wSpX - 0.06) * 11.5) - 0.5;' +
          'let pierW = mix(0.085, 0.125, smoothstep(deckY, -0.004, dir.y)) + smoothstep(deckY - 0.0065, deckY, dir.y) * 0.075;' +
          'let deckHalfH = max(0.0034, pxCover * 2.2);' +
          'let isUpperDeck = (abs(dir.y - (deckY + deckHalfH * 0.45)) < deckHalfH * 0.55);' +
          'let isDeck = isUpperDeck || (abs(dir.y - (deckY - deckHalfH * 0.50)) < deckHalfH * 0.42);' +
          'let isPier = (dir.y < deckY && abs(pierCell) < pierW);' +
          'let diagA = abs(fract(wSpX * 76.0 + dir.y * 96.0) - 0.5); let diagB = abs(fract(wSpX * 76.0 - dir.y * 96.0) - 0.5);' +
          'let vertPost = abs(fract(wSpX * 76.0) - 0.5);' +
          'let isTruss = (trussEnv > 0.04 && dir.y >= deckY && dir.y < trussTopY && (abs(dir.y - trussTopY) < max(0.0016, pxCover * 1.15) || min(min(diagA, diagB), vertPost * 1.15) < max(0.11, pxCover * 55.0)));' +
          'if (isDeck || isPier || isTruss) {' +
            'var brCol = select(vec3<f32>(0.24, 0.31, 0.40), vec3<f32>(0.52, 0.58, 0.66), isPier || isUpperDeck);' +
            'if (u.u_timeMode > 1.5) {' +
              'let lampDot = smoothstep(0.24, 0.0, abs(fract(wSpX * 36.0) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH + 0.0018)), 0.0020);' +
              'let carHead = smoothstep(0.06, 0.0, abs(fract((wSpX - u.u_time * 0.032) * 7.5) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH * 0.5)), 0.0015);' +
              'let carTail = smoothstep(0.06, 0.0, abs(fract((wSpX + u.u_time * 0.028) * 6.5) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH * 0.4)), 0.0015);' +
              'brCol = brCol * select(0.52, 0.14 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.88, 0.62) * lampDot * 1.75 + vec3<f32>(1.0, 0.96, 0.88) * carHead * 1.65 + vec3<f32>(1.0, 0.18, 0.14) * carTail * 1.55;' +
            '}' +
            'col = mix(brCol, horSky * 0.72, clamp(0.14 + badSky * 0.42 + u.u_weatherA.z * 0.62, 0.10, 0.96));' +
          '}' +
        '}' +
      '}' +
      'if (dir.y >= -0.002 && dir.y < 0.052 && wSpX < -0.14) {' +
        'let tipSlope = smoothstep(-0.34, -0.15, wSpX);' +
        'let bwTop = 0.036 - tipSlope * 0.017; let deckTop = bwTop + 0.0042 * (1.0 - tipSlope * 0.65); let parapetTop = deckTop + 0.0048 * (1.0 - tipSlope);' +
        'let farTetraTop = (bwTop * 0.86) * smoothstep(-0.30, -0.155, wSpX) * (0.62 + 0.52 * ridgedFbm(vec2<f32>(wSpX * 46.0, 1.7)));' +
        'if (dir.y < parapetTop || (wSpX > -0.29 && dir.y < farTetraTop)) {' +
          'let concTex = fbm(vec2<f32>(wSpX * 160.0, dir.y * 320.0));' +
          'var concCol = mix(vec3<f32>(0.40, 0.43, 0.47), vec3<f32>(0.72, 0.75, 0.78), clamp((dir.y + 0.002) / max(0.005, parapetTop + 0.002), 0.0, 1.0)) * (0.86 + 0.24 * concTex);' +
          'let bwLit = (0.68 + 0.32 * max(sunDir.y, 0.0)) * select(1.0 - badSky * 0.34, 0.24 * nightMoonMul, u.u_timeMode > 2.5);' +
          'col = mix(concCol * bwLit, horSky * 0.72, clamp(0.16 + badSky * 0.38 + u.u_weatherA.z * 0.62, 0.14, 0.92));' +
        '}' +
      '}' +
      'var inLhTower = false; let lhCenter = vec2<f32>(lhX, 0.103); let relBeam = vec2<f32>(wSpX, dir.y) - lhCenter;' +
      'if (abs(wSpX - lhX) < 0.024 && dir.y >= 0.017 && dir.y < 0.119) {' +
        'let lhH = (dir.y - 0.017) / 0.102; let dxLh = wSpX - lhX;' +
        'var lhW = mix(0.0115, 0.0074, clamp((lhH - 0.13) / 0.61, 0.0, 1.0));' +
        'if (lhH < 0.13) { lhW = 0.0148; } else if (lhH >= 0.74 && lhH < 0.79) { lhW = 0.0122; } else if (lhH >= 0.79 && lhH < 0.90) { lhW = 0.0072; } else if (lhH >= 0.90) { lhW = 0.0080 * (1.0 - clamp((lhH - 0.90) / 0.10, 0.0, 0.92)); }' +
        'if (abs(dxLh) < lhW) {' +
          'let sx = clamp(dxLh / max(0.0005, lhW), -1.0, 1.0);' +
          'let cylN = normalize(vec3<f32>(sx, 0.14, -sqrt(max(0.05, 1.0 - sx * sx))));' +
          'let cylLit = 0.34 + 0.80 * max(dot(cylN, sunDir), 0.0);' +
          'var lhCol = vec3<f32>(0.94, 0.95, 0.96);' +
          'if (lhH < 0.13) { lhCol = vec3<f32>(0.36, 0.39, 0.42); }' +
          'else if (lhH > 0.36 && lhH < 0.58) { lhCol = vec3<f32>(0.84, 0.16, 0.15); }' +
          'else if (lhH >= 0.79 && lhH < 0.90) { lhCol = mix(vec3<f32>(0.42, 0.66, 0.80), vec3<f32>(1.0, 0.94, 0.64) * 2.4, lhActive); }' +
          'else if (lhH >= 0.90) { lhCol = vec3<f32>(0.76, 0.15, 0.14); }' +
          'col = mix(select(lhCol * cylLit, lhCol, lhH >= 0.79 && lhH < 0.90 && lhActive > 0.2), horSky * 0.94, 0.22 + u.u_weatherA.z * 0.48);' +
          'inLhTower = true;' +
        '}' +
      '}' +
      'if (lhActive > 0.05 && !inLhTower) {' +
        'let lhDir3 = normalize(vec3<f32>(sin(lhX / 2.15), 0.103, cos(lhX / 2.15)));' +
        'let lhPos3 = vec3<f32>(0.0, 4.08, 1.82) + lhDir3 * 360.0;' +
        'let bDir1 = normalize(vec3<f32>(cosAz, -0.026, sinAz)); let bDir2 = normalize(vec3<f32>(-cosAz, -0.026, -sinAz));' +
        'let w0Lh = ori - lhPos3; var volBeam = 0.0;' +
        'let b1 = dot(dir, bDir1); let d1 = dot(dir, w0Lh); let e1 = dot(bDir1, w0Lh); let den1 = max(1e-4, 1.0 - b1 * b1);' +
        'let t1Cl = (b1 * e1 - d1) / den1; let s1Cl = (e1 - b1 * d1) / den1;' +
        'if (t1Cl > 0.0 && s1Cl > 0.5) { let perp1 = length((ori + dir * t1Cl) - (lhPos3 + bDir1 * s1Cl)); let pr1 = perp1 / (0.55 + s1Cl * 0.024); volBeam = volBeam + (exp(-pr1 * pr1 * 2.1) * 0.78) * exp(-s1Cl * 0.0085); }' +
        'let b2 = dot(dir, bDir2); let d2 = dot(dir, w0Lh); let e2 = dot(bDir2, w0Lh); let den2 = max(1e-4, 1.0 - b2 * b2);' +
        'let t2Cl = (b2 * e2 - d2) / den2; let s2Cl = (e2 - b2 * d2) / den2;' +
        'if (t2Cl > 0.0 && s2Cl > 0.5) { let perp2 = length((ori + dir * t2Cl) - (lhPos3 + bDir2 * s2Cl)); let pr2 = perp2 / (0.55 + s2Cl * 0.024); volBeam = volBeam + (exp(-pr2 * pr2 * 2.1) * 0.78) * exp(-s2Cl * 0.0085); }' +
        'let faceCam = max(pow(max(0.0, dot(vec2<f32>(cosAz, sinAz), -normalize(lhDir3.xz))), 24.0), pow(max(0.0, dot(vec2<f32>(-cosAz, -sinAz), -normalize(lhDir3.xz))), 24.0));' +
        'let lensFlash = exp(-length(relBeam) * 125.0) * (0.14 + 2.3 * faceCam);' +
        'col = col + vec3<f32>(1.0, 0.94, 0.72) * (1.35 + u.u_weatherA.z * 0.85) * (volBeam * 0.68 + lensFlash) * lhActive * 0.56;' +
      '}' +
      'var preHitBw = false; var preTBw = 1.20; var preBwMat = 0.0; var preBwHighOpaque = false;' +
      'if (dir.y < 0.0005 && uv.y < 0.92 && dir.z > 0.04) {' +
        'let invBwD = 1.0 / select(dir, vec3<f32>(1e-5), abs(dir) < vec3<f32>(1e-5));' +
        'let bwT1 = (vec3<f32>(-24.0, -3.5, 0.25) - ori) * invBwD; let bwT2 = (vec3<f32>(24.0, 3.65, 10.6) - ori) * invBwD;' +
        'let bwNear = max(max(min(bwT1.x, bwT2.x), min(bwT1.y, bwT2.y)), min(bwT1.z, bwT2.z));' +
        'let bwFar = min(min(max(bwT1.x, bwT2.x), max(bwT1.y, bwT2.y)), max(bwT1.z, bwT2.z));' +
        'preTBw = max(0.35, bwNear); var prevTBw = preTBw; let maxTBw = min(20.5, bwFar);' +
        'if (maxTBw >= preTBw) {' +
          'for (var i: i32 = 0; i < 80; i = i + 1) {' +
            'let bpBw = ori + dir * preTBw;' +
            'if (bpBw.y > 3.70 && dir.y >= 0.0) { break; }' +
            'let bd = mapBreakwaterScene(bpBw, &preBwMat);' +
            'if (bd < 0.0006) {' +
              'preHitBw = true; var tLo = prevTBw; var tHi = preTBw;' +
              'for (var bi: i32 = 0; bi < 5; bi = bi + 1) {' +
                'let tMid = (tLo + tHi) * 0.5;' +
                'if (mapBreakwaterScene(ori + dir * tMid, &preBwMat) < 0.0) { tHi = tMid; } else { tLo = tMid; }' +
              '}' +
              'preTBw = (tLo + tHi) * 0.5; break;' +
            '}' +
            'prevTBw = preTBw; preTBw = preTBw + max(0.007, bd * 0.78);' +
            'if (preTBw > maxTBw) { break; }' +
          '}' +
        '}' +
        'if (preHitBw && (ori + dir * preTBw).y > max(0.85, u.u_waveAmp * 1.45 + 0.65)) { preBwHighOpaque = true; }' +
      '}' +
      '/*W_BW_MAIN_E*/' +
      /* ── 共通水面レイマーチング & 光学シェーディング ── */
      'var waterDist = 1550.0;' +
      'var bwBlocksWater = false;' +
      '/*W_BW_GATE_S*/' +
      'bwBlocksWater = preBwHighOpaque;' +
      '/*W_BW_GATE_E*/' +
      'if (dir.y < 0.045 && !bwBlocksWater) {' +
        'var p = vec3<f32>(0.0);' +
        'let dist = raymarchSea(ori, dir, u.u_time, u.u_waveAmp, &p);' +
        'waterDist = dist; waveH = p.y;' +
        'let relP = p - ori; let stormN = clamp((u.u_waveAmp - 1.6) / 2.4, 0.0, 1.0);' +
        'let eps = max(mix(0.016, 0.042, stormN), dot(relP, relP) * mix(0.00008, 0.00018, stormN));' +
        'n = getSeaNormal(p, eps, u.u_time, u.u_waveAmp);' +
        'let rawWindSea = abs(u.u_weatherB.y); let windNormSea = clamp(rawWindSea / 20.0, 0.0, 1.0);' +
        'let effAmpSea = max(u.u_waveAmp, pow(windNormSea, 1.65) * 1.45);' +
        'let texN1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p.xz * vec2<f32>(1.35, 1.85) + vec2<f32>(-u.u_time * rawWindSea * 0.038, u.u_time * 0.14)) * 0.012, 0.0).rgb - 0.5;' +
        'let texN2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * p.xz * vec2<f32>(2.9, 3.8)) * 0.018, 0.0).rgb - 0.5;' +
        'let windGain = (0.045 + pow(windNormSea, 0.85) * 1.15);' +
        'let fineSlope = (texN1.rg * 0.165 + texN2.gb * 0.115) * exp(-dist * 0.0085) * mix(0.58, 1.12, smoothstep(0.08, 0.65, u.u_waveAmp)) * windGain;' +
        'n = normalize(n + vec3<f32>(fineSlope.x, 0.0, fineSlope.y));' +
        'let cosTheta = clamp(max(dot(n, -dir), 0.0), 0.0, 1.0);' +
        'fresnel = clamp(0.02 + 0.98 * pow(max(0.0, 1.0 - cosTheta), 4.6), 0.0, 0.96);' +
        'refl = getUnifiedSky(reflect(dir, n), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
        'let polCut = clamp(u.u_polarized, 0.0, 1.0);' +
        'let crestHeight = clamp((waveH - u.u_waterDeep.w) / max(0.15, u.u_waveAmp), -1.0, 1.2);' +
        'let selfShadow = clamp(0.14 + 0.86 * smoothstep(-0.88, 0.54, crestHeight), 0.10, 1.0);' +
        'let slopeSun = clamp(0.46 + 0.54 * dot(n, sunDir), 0.22, 1.12);' +
        'let thinCrest = smoothstep(0.08, 0.86, crestHeight) * (0.45 + 0.55 * max(0.0, -n.z));' +
        'let waveSss = sssCol * (0.035 + 0.58 * thinCrest);' +
        'var sea = mix(deepWater * selfShadow * slopeSun + waveSss, refl, clamp(fresnel * mix(0.76, 0.18, polCut) + 0.025, 0.0, 0.92));' +
        'let isMagmaW = (u.u_spotParams[0].w > 0.5);' +
        'if (isMagmaW) {' +
          'let crack = smoothstep(0.56, 0.88, ridgedFbm(p.xz * 0.42 + vec2<f32>(0.0, u.u_time * 0.18)));' +
          'let crust = mix(vec3<f32>(0.05, 0.04, 0.045), vec3<f32>(0.18, 0.05, 0.02), fbm(p.xz * 0.85));' +
          'sea = mix(crust, vec3<f32>(3.2, 0.72, 0.06), crack * (0.85 + 0.25 * sin(u.u_time * 2.4 + p.x)));' +
        '} else {' +
          'let distRough = clamp(0.024 + (1.0 - exp(-dist * 0.0038)) * 0.16, 0.020, 0.24);' +
          'let oceanBrdf = ggxSeaSpec(n, -dir, sunDir, distRough, 0.022) * 0.72;' +
          'sea = sea + sunCol * oceanBrdf * (1.0 - badSky * 0.94) * mix(0.78, 0.32, polCut);' +
          'if (hlPower > 0.01 && dist < 48.0) {' +
            'let toSeaHl = p - hlOri; let dSeaHl = length(toSeaHl); let lSeaHl = -toSeaHl / max(dSeaHl, 0.001);' +
            'let cosSeaHl = dot(-lSeaHl, hlAim);' +
            'let coneSeaHl = smoothstep(0.972, 0.996, cosSeaHl) * 1.85 + smoothstep(0.89, 0.975, cosSeaHl) * 0.24;' +
            'let attSeaHl = 1.0 / (1.0 + 0.036 * dSeaHl * dSeaHl);' +
            'sea = sea + hlCol * (sssCol * 0.55 + vec3<f32>(ggxSeaSpec(n, -dir, lSeaHl, distRough, 0.028) * 2.4)) * coneSeaHl * attSeaHl;' +
          '}' +
          'let foamTex = ridgedFbm(vec2<f32>(p.x * 1.65 - u.u_time * rawWindSea * 0.08, p.z * 2.05 + u.u_time * 1.15));' +
          'let whitecap = smoothstep(effAmpSea * 0.34, effAmpSea * 0.86, waveH - u.u_waterDeep.w) * smoothstep(0.16, 0.85, effAmpSea) * foamTex;' +
          'let shoreInfo = sampleShoreLut(p.x);' +
          'let shoreFoam = smoothstep(1.85, 0.0, max(0.0, p.z - shoreInfo.x)) * smoothstep(0.12, 0.65, foamTex) * smoothstep(0.04, 0.30, effAmpSea);' +
          'let foamCol = select(vec3<f32>(0.96, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5);' +
          'let totalFoamM = clamp(max(whitecap, shoreFoam * 0.92), 0.0, 0.96);' +
          'sea = mix(sea, foamCol, totalFoamM);' +
          'let seaCondM = u.u_skyTwilight.w;' +
          'if (abs(seaCondM - 2.0) < 0.2) { sea = mix(sea, vec3<f32>(0.16, 0.22, 0.11) * select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5), 0.58 * exp(-dist * 0.006)); }' +
          'else if (abs(seaCondM - 3.0) < 0.2) { let rtBandM = smoothstep(0.38, 0.82, fbm(p.xz * 0.08 + vec2<f32>(u.u_time * 0.04, 0.0))); sea = mix(sea, vec3<f32>(0.36, 0.10, 0.06) * select(1.0, 0.15, u.u_timeMode > 2.5), rtBandM * 0.62 * exp(-dist * 0.005)); if (u.u_timeMode > 1.5) { sea = sea + vec3<f32>(0.08, 0.52, 1.0) * clamp(totalFoamM * 1.4 + rtBandM * 0.28, 0.0, 1.0) * 1.45 * exp(-dist * 0.015); } }' +
          'else if (abs(seaCondM - 4.0) < 0.2) { let kearashiM = smoothstep(0.28, 0.82, fbm(p.xz * 0.18 - vec2<f32>(u.u_time * 0.22, u.u_time * 0.14))) * exp(-dist * 0.012); sea = mix(sea, horSky * 0.92 + vec3<f32>(0.18), kearashiM * 0.56); }' +
        '}' +
        'if (dist < 1549.5) {' +
          'let pureFogSeaM = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);' +
          'let fogAmtSea = clamp(pureFogSeaM + u.u_weatherA.y * 0.16, 0.0, 1.0);' +
          'let horizonBlend = clamp(exp(-dist * (0.00055 + pow(max(0.0, fogAmtSea), 1.35) * 0.034)) * smoothstep(1550.0, 960.0, dist), 0.0, 1.0);' +
          'col = mix(horSky * 0.90, sea, horizonBlend);' +
        '}' +
      '}' +
      /* ── SPOT 0 防波堤・テトラ・貨物船・3面飛沫シェーディング ── */
      '/*W_BW_SHADE_S*/' +
      'let shipScreenX = ((-130.0 + fract(u.u_time * 0.0040) * 520.0) / 310.0) * 2.15;' +
      'let sDx = wSpX - shipScreenX;' +
      'if (abs(sDx) < 0.032 && dir.y >= -0.0012 && dir.y < 0.0135) {' +
        'let hullTop = mix(0.0034, 0.0048, smoothstep(0.010, 0.025, sDx));' +
        'let inHull = (sDx > -0.024 && sDx < 0.023 + max(0.0, dir.y) * 1.35 && dir.y < hullTop);' +
        'let inBridge = (sDx > -0.018 && sDx < -0.006 && dir.y >= hullTop && dir.y < 0.0092);' +
        'if (inHull || inBridge) {' +
          'var vCol = select(vec3<f32>(0.13, 0.17, 0.23), vec3<f32>(0.88, 0.91, 0.94), inBridge);' +
          'if (inHull && dir.y < 0.0011) { vCol = vec3<f32>(0.48, 0.14, 0.12); }' +
          'if (u.u_timeMode > 1.5) { vCol = vCol * select(0.48, 0.14 * nightMoonMul, u.u_timeMode > 2.5); }' +
          'col = mix(vCol, horSky * 0.96, clamp(0.42 + badSky * 0.35 + u.u_weatherA.z * 0.45, 0.38, 0.96));' +
        '}' +
      '}' +
      'if (preHitBw && (preBwHighOpaque || preTBw < waterDist + 0.05)) {' +
        'let tBw = preTBw; solidHitDist = tBw; let matId = preBwMat; let hp = ori + dir * tBw;' +
        'let geomN = calcBreakwaterNormal(hp); var bn = geomN;' +
        'let distFadeBw = exp(-tBw * 0.050); let wTri = abs(geomN); let triW = wTri / max(1e-4, wTri.x + wTri.y + wTri.z);' +
        'let concMacro = fbm(hp.xz * 1.45) * triW.y + fbm(vec2<f32>(hp.x * 0.85, hp.y) * 1.45 + 3.1) * triW.z + fbm(vec2<f32>(hp.z * 0.85, hp.y) * 1.45 + 8.3) * triW.x;' +
        'let coarseGravel = (noise(hp.xz * 72.0) * triW.y + noise(vec2<f32>(hp.x, hp.y) * 72.0) * triW.z + noise(vec2<f32>(hp.z, hp.y) * 72.0) * triW.x) - 0.5;' +
        'let fineSand = (noise(hp.xz * 210.0) * triW.y + noise(vec2<f32>(hp.x, hp.y) * 210.0) * triW.z + noise(vec2<f32>(hp.z, hp.y) * 210.0) * triW.x) - 0.5;' +
        'let bwAo = clamp(calcBreakwaterAO(hp, geomN, matId) * (0.84 + 0.16 * geomN.y), 0.34, 1.0);' +
        'let bwShd = calcBreakwaterShadow(hp + geomN * 0.035, sunDir);' +
        'let aggSample = gravelAggregateBw(hp.xz * 36.0 + vec2<f32>(hp.y * 16.0, -hp.y * 13.0));' +
        'bn = normalize(bn + vec3<f32>(coarseGravel * 0.45 + (aggSample.x - 0.35) * 0.25, fineSand * 0.4, -coarseGravel * 0.45) * distFadeBw);' +
        'let lScale = select(1.0, 0.34 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.32);' +
        'let dryGray = vec3<f32>(0.68, 0.67, 0.65) - concMacro * 0.10 + coarseGravel * 0.16 + fineSand * 0.12;' +
        'let rubbleCol = mix(vec3<f32>(0.16, 0.18, 0.20), vec3<f32>(0.36, 0.34, 0.30), concMacro * 0.6 + 0.2);' +
        'let deckCol = vec3<f32>(0.58, 0.60, 0.63) - concMacro * 0.10 + coarseGravel * 0.13;' +
        'var concBase = select(select(deckCol, dryGray, matId > 1.5), rubbleCol, matId > 2.5);' +
        'let permReachY = -0.14 + min(0.18, u.u_waveAmp * 0.11);' +
        'let wetBand = max(smoothstep(permReachY + 0.08, permReachY - 0.06, hp.y), smoothstep(0.10, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * 0.78);' +
        'let mossZone = smoothstep(0.28, 0.0, abs(hp.y - (permReachY - 0.03))) * smoothstep(0.32, 0.74, concMacro);' +
        'concBase = mix(concBase, vec3<f32>(0.14, 0.30, 0.06), mossZone * 0.82);' +
        'if (u.u_weatherB.x > 1.05) {' +
          'let bwSnow = smoothstep(0.08, 0.52, bn.y + (concMacro - 0.44) * 0.38) * smoothstep(permReachY - 0.12, permReachY + 0.14, hp.y) * smoothstep(1.05, 1.75, u.u_weatherB.x);' +
          'concBase = mix(concBase, vec3<f32>(0.96, 0.98, 1.0), bwSnow * 0.95);' +
        '}' +
        'let skyFill = mix(vec3<f32>(0.52, 0.58, 0.66), horSky * 0.88 + vec3<f32>(0.36, 0.39, 0.42), 0.5 + 0.5 * bn.y) * select(1.0, 1.14, isSummerS);' +
        'let directSunBw = sunCol * max(dot(bn, sunDir), 0.0) * (0.34 + 0.66 * bwShd) * 0.64;' +
        'var litBw = concBase * mix(1.0, 0.52, wetBand) * (skyFill + directSunBw) * bwAo * lScale;' +
        'let specBw = ggxSeaSpec(bn, -dir, sunDir, mix(0.82, 0.06, wetBand), 0.028) * (0.28 + 0.72 * bwShd) * (1.0 - badSky * 0.78);' +
        'litBw = litBw + sunCol * specBw * (0.4 + 1.4 * wetBand);' +
        'if (hlPower > 0.01) {' +
          'let toBwHl = hp - hlOri; let dBwHl = length(toBwHl); let lBwHl = -toBwHl / max(dBwHl, 0.001);' +
          'let cosBwHl = dot(-lBwHl, hlAim);' +
          'let coneBwHl = smoothstep(0.972, 0.996, cosBwHl) * 1.85 + smoothstep(0.89, 0.975, cosBwHl) * 0.24;' +
          'litBw = litBw + hlCol * (concBase * max(dot(bn, lBwHl), 0.0) + vec3<f32>(ggxSeaSpec(bn, -dir, lBwHl, 0.12, 0.025) * wetBand * 1.8)) * coneBwHl / (1.0 + 0.036 * dBwHl * dBwHl);' +
        '}' +
        'col = litBw;' +
        'if (u.u_weatherA.z > 0.05) {' +
          'col = mix(col, horSky * 0.85, clamp((1.0 - exp(-tBw * 0.012 * u.u_weatherA.z)) * 0.55, 0.0, 0.55));' +
        '}' +
      '}' +
      'let maxSolidT = select(120.0, solidHitDist, solidHitDist < 900.0);' +
      'let effAmpSp = max(u.u_waveAmp, pow(clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0), 1.65) * 1.45);' +
      'if (effAmpSp > 0.18 && dir.y < 0.22 && dir.z > 0.12) {' +
        'let sprayInt = clamp((effAmpSp - 0.18) / 1.25, 0.0, 1.55);' +
        'let mistBaseCol = select(mix(horSky * 0.82, vec3<f32>(0.97, 0.99, 1.0), 0.76) + sunCol * 0.14, vec3<f32>(0.16, 0.24, 0.36) * nightMoonMul, u.u_timeMode > 2.5);' +
        'let zPlanes = array<f32, 3>(4.75, 6.15, 7.65);' +
        'for (var spL: i32 = 0; spL < 3; spL = spL + 1) {' +
          'let fSp = f32(spL); let zPlane = zPlanes[spL]; let tSp = (zPlane - ori.z) / max(0.14, dir.z);' +
          'if (tSp > 0.5 && tSp < maxSolidT + 0.45) {' +
            'let wSp = ori + dir * tSp;' +
            'if (wSp.y > -0.45 && wSp.y < 3.6) {' +
              'let waveAtTetra = -mapLow(vec3<f32>(wSp.x, 0.0, zPlane + 0.8), u.u_time, effAmpSp);' +
              'let slotSeed = hash21(vec2<f32>(floor((wSp.x + fSp * 0.7) / 2.08), fSp * 7.3 + 2.1));' +
              'let arcT = fract(u.u_time * (0.52 + slotSeed * 0.22) + slotSeed * 5.3);' +
              'let burstEnv = smoothstep(0.0, 0.24, arcT) * pow(max(0.0, 1.0 - smoothstep(0.22, 0.96, arcT)), 1.35) * smoothstep(-0.22, 0.22 + effAmpSp * 0.25, waveAtTetra);' +
              'if (burstEnv > 0.02) {' +
                'let relY = wSp.y - max(-0.25, waveAtTetra * 0.65);' +
                'let hNorm = clamp(relY / max(0.22, (0.48 + sprayInt * 1.95) * (0.55 + slotSeed * 0.75) * (arcT * (1.42 - arcT * 0.85))), 0.0, 1.25);' +
                'let fanX = wSp.x - u.u_weatherB.y * 0.075 * pow(max(0.0, relY), 1.15);' +
                'let sheetFingers = ridgedFbm(vec2<f32>(fanX * 2.9 - relY * 0.38, relY * 0.76 - arcT * 2.5));' +
                'let jetAlpha = smoothstep(mix(0.60, 0.32, burstEnv * sprayInt), 0.88, sheetFingers) * smoothstep(1.12, 0.05, hNorm) * smoothstep(-0.10, 0.12, relY) * burstEnv;' +
                'col = mix(col, mistBaseCol, clamp(jetAlpha * 0.82, 0.0, 0.86));' +
              '}' +
            '}' +
          '}' +
        '}' +
      '}' +
      '/*W_BW_SHADE_E*/' +
      /* ── Phase 2: SPOT 1〜10 固有ブロック ── */
      '/*W_RISO_MAIN_S*/' +
      'let isSpot2R = (abs(SPOT_IDX - 2.0) < 0.2);' +
      'let isSpot4R = (abs(SPOT_IDX - 4.0) < 0.2);' +
      'if (dir.y >= -0.004 && dir.y < 0.16 && wSpX < -0.25) {' +
        'let islFade = smoothstep(-0.25, -0.55, wSpX) * smoothstep(-2.4, -1.6, wSpX);' +
        'let islH = (0.012 + fbm(vec2<f32>(wSpX * 1.6 + 2.4, 1.5)) * 0.044) * islFade;' +
        'if (dir.y < islH) {' +
          'var islCol = mix(vec3<f32>(0.18, 0.28, 0.38), vec3<f32>(0.10, 0.17, 0.24), clamp((islH - dir.y) / max(0.002, islH), 0.0, 1.0));' +
          'if (u.u_timeMode > 2.5) { islCol = islCol * 0.16 * nightMoonMul; }' +
          'col = mix(islCol, horSky * 0.96, clamp(0.54 + badSky * 0.28 + u.u_weatherA.z * 0.34, 0.46, 0.98));' +
        '}' +
        'if (isSpot2R && abs(wSpX + 0.62) < 0.014 && dir.y >= 0.024 && dir.y < 0.068) {' +
          'let lhH = (dir.y - 0.024) / 0.044;' +
          'let lhAct = clamp(select(0.0, 1.0, u.u_timeMode > 1.5) + badSky * 0.65, 0.0, 1.0);' +
          'let lhC = select(select(vec3<f32>(0.94, 0.95, 0.96), vec3<f32>(0.12, 0.14, 0.18), lhH > 0.30 && lhH < 0.56), vec3<f32>(1.0, 0.94, 0.64) * 2.2, lhH >= 0.78 && lhAct > 0.2);' +
          'col = mix(lhC, horSky * 0.94, 0.35 + u.u_weatherA.z * 0.42);' +
        '}' +
      '}' +
      'var tReef = 0.45; var hitReef = false; var prevTR = 0.45;' +
      'if (dir.y < 0.24 && dir.y > -0.98 && dir.x > -0.98) {' +
        'for (var ri: i32 = 0; ri < 88; ri = ri + 1) {' +
          'let rp = ori + dir * tReef;' +
          'if (rp.y < -2.6 || rp.z > 56.0 || (rp.y > 4.2 && dir.y > -0.01)) { break; }' +
          'let diffY = rp.y - getReefIsoSurfaceYCore(rp.xz, false, isSpot2R, isSpot4R);' +
          'if (diffY <= 0.03) {' +
            'hitReef = true; var tLo = prevTR; var tHi = tReef;' +
            'for (var bi: i32 = 0; bi < 6; bi = bi + 1) {' +
              'let tm = (tLo + tHi) * 0.5; let mp = ori + dir * tm;' +
              'if (mp.y - getReefIsoSurfaceYCore(mp.xz, true, isSpot2R, isSpot4R) <= 0.0) { tHi = tm; } else { tLo = tm; }' +
            '}' +
            'tReef = (tLo + tHi) * 0.5; break;' +
          '}' +
          'prevTR = tReef; tReef = tReef + max(0.038, diffY * 0.46);' +
        '}' +
      '}' +
      'if (hitReef && tReef < waterDist + 0.12) {' +
        'solidHitDist = tReef; let hpR = ori + dir * tReef;' +
        'let nR = calcReefIsoNormal(hpR.xz, isSpot2R, isSpot4R);' +
        'let vbR = voronoiRockBlock(hpR.xz * 0.58); let grR = noise(hpR.xz * 48.0 + hpR.y * 36.0);' +
        'let rockAlbR = mix(vec3<f32>(0.22, 0.21, 0.20), vec3<f32>(0.48, 0.45, 0.40), vbR.x * 0.65 + grR * 0.35);' +
        'let wetR = smoothstep(0.55 + u.u_waveAmp * 0.22, -0.05, hpR.y);' +
        'let lScR = select(1.0, 0.30 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
        'var litR = mix(rockAlbR, rockAlbR * 0.34, wetR) * (horSky * (0.28 + 0.26 * max(nR.y, 0.0)) + sunCol * 0.24 * max(dot(nR, sunDir), 0.0)) * lScR;' +
        'litR = litR + sunCol * 0.24 * ggxSeaSpec(nR, -dir, sunDir, mix(0.75, 0.08, wetR), 0.03) * (0.3 + 1.2 * wetR);' +
        'let foamR = smoothstep(0.28, -0.02, hpR.y - u.u_waterDeep.w) * smoothstep(0.28, 0.78, ridgedFbm(hpR.xz * 2.2 - vec2<f32>(0.0, u.u_time * 1.4)));' +
        'col = mix(litR, select(vec3<f32>(0.96, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42), u.u_timeMode > 2.5), foamR * 0.88);' +
      '}' +
      '/*W_RISO_MAIN_E*/' +
      '/*W_CAPE_MAIN_S*/' +
      'if (dir.x < 0.95 && dir.y > -0.96 && dir.z > 0.08) {' +
        'var tC = max(14.0, (19.0 - ori.z) / max(0.05, dir.z)); var hitC = false;' +
        'for (var ci: i32 = 0; ci < 56; ci = ci + 1) {' +
          'let cp = ori + dir * tC; if (cp.y < -6.5 || cp.x > 18.0 || cp.z > 132.0) { break; }' +
          'let cd = mapCape3D(cp);' +
          'if (cd < 0.09) { hitC = true; break; }' +
          'tC = tC + max(0.18 + max(0.0, tC - 36.0) * 0.012, cd * 0.76); if (tC > 132.0) { break; }' +
        '}' +
        'if (hitC && tC < solidHitDist) {' +
          'solidHitDist = tC; let hpC = ori + dir * tC; let nC = calcCapeNormal3D(hpC);' +
          'let folMask = smoothstep(2.2, 5.8, hpC.y) * smoothstep(0.35, 0.78, nC.y);' +
          'let rockC = mix(vec3<f32>(0.18, 0.17, 0.16), vec3<f32>(0.42, 0.38, 0.34), fbm(hpC.xz * 0.45));' +
          'let albC = mix(rockC, u.u_envLut[1].rgb, folMask * 0.85);' +
          'let lScC = select(1.0, 0.28 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
          'let litC = albC * (horSky * 0.34 + sunCol * 0.24 * max(dot(nC, sunDir), 0.0)) * lScC;' +
          'col = mix(horSky * 0.90, litC, exp(-max(0.0, tC - 26.0) * (0.004 + u.u_weatherA.z * 0.028)));' +
        '}' +
      '}' +
      '/*W_CAPE_MAIN_E*/' +
      '/*W_OFF_MAIN_S*/' +
      'if (dir.y < 0.28 && dir.z > 0.05) {' +
        'var tD = 0.65; var dMat = 0.0; var hitD = false;' +
        'let dOri = ori - vec3<f32>(0.0, u.u_boatMotion.x, 0.0);' +
        'let rotDeck = rotZ3(u.u_boatMotion.z) * rotX3(u.u_boatMotion.y);' +
        'let rDirL = rotDeck * dir;' +
        'for (var di: i32 = 0; di < 64; di = di + 1) {' +
          'let qD = rotDeck * (dOri + dir * tD);' +
          'if (tD > 8.5 || qD.z > 6.5) { break; }' +
          'let dd = mapOffshoreTrawlDeck3D(qD, &dMat);' +
          'if (dd < 0.004) { hitD = true; break; }' +
          'tD = tD + max(0.024, dd * 0.80);' +
        '}' +
        'if (hitD) {' +
          'solidHitDist = tD; let qD = rotDeck * (dOri + dir * tD);' +
          'let nD = calcOffshoreDeckNormal3D(qD);' +
          'var albD = vec3<f32>(0.92, 0.94, 0.97);' +
          'if (dMat > 4.5) { albD = vec3<f32>(0.82, 0.86, 0.92); }' +
          'else if (dMat > 3.5) { albD = vec3<f32>(0.06, 0.42, 0.72); }' +
          'else if (dMat > 2.5) { albD = vec3<f32>(0.06, 0.24, 0.56); }' +
          'else if (dMat > 1.5) { albD = mix(vec3<f32>(0.58, 0.35, 0.16), vec3<f32>(0.10, 0.06, 0.03), smoothstep(0.06, 0.0, abs(fract(qD.z * 22.0) - 0.5))); }' +
          'let lScD = select(1.0, 0.24 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
          'let litD = albD * (horSky * (0.34 + 0.28 * max(nD.y, 0.0)) + sunCol * 0.24 * max(dot(nD, sunDir), 0.0)) * lScD;' +
          'col = litD + sunCol * 0.24 * ggxSeaSpec(nD, -rDirL, sunDir, 0.18, 0.04);' +
        '}' +
      '}' +
      '/*W_OFF_MAIN_E*/' +
      '/*W_BROOK_MAIN_S*/' +
      'var tBrk = 1.2; var matBrk = 1.0; var hitBrk = false;' +
      'if (dir.y < 0.46) {' +
        'for (var bi: i32 = 0; bi < 96; bi = bi + 1) {' +
          'let bp = ori + dir * tBrk;' +
          'if (tBrk > 130.0 || bp.y < -2.2) { break; }' +
          'let bd = mapBrookPondScene(bp, &matBrk);' +
          'if (bd < 0.03) { hitBrk = true; break; }' +
          'tBrk = tBrk + max(0.08, bd * 0.65);' +
        '}' +
      '}' +
      'if (hitBrk && (tBrk < waterDist || dir.y >= 0.0)) {' +
        'solidHitDist = tBrk; let hpB = ori + dir * tBrk; let nB = calcBrookPondNormal(hpB);' +
        'let lScB = select(1.0, 0.28 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
        'var albB = u.u_envLut[1].rgb * (0.75 + 0.45 * fbm(hpB.xz * 0.45));' +
        'if (matBrk > 6.5) { albB = vec3<f32>(0.12, 0.14, 0.18); }' +
        'else if (matBrk > 5.5) { albB = vec3<f32>(0.82, 0.78, 0.70); }' +
        'else if (matBrk < 1.5) { albB = vec3<f32>(0.24, 0.22, 0.18); }' +
        'var litB = albB * (horSky * 0.36 + sunCol * 0.24 * max(dot(nB, sunDir), 0.0)) * lScB;' +
        'if (matBrk > 5.5 && matBrk < 6.5 && u.u_timeMode > 1.5) { litB = litB + vec3<f32>(1.0, 0.80, 0.36) * 0.42; }' +
        'col = mix(horSky * 0.90, litB, exp(-max(0.0, tBrk - 28.0) * (0.006 + u.u_weatherA.z * 0.03)));' +
      '}' +
      '/*W_BROOK_MAIN_E*/' +
      '/*W_BAY_MAIN_S*/' +
      'var tBay = 0.8; var matBay = 1.0; var hitBay = false;' +
      'for (var yi: i32 = 0; yi < 84; yi = yi + 1) {' +
        'let yp = ori + dir * tBay;' +
        'if (tBay > 82.0 || yp.y < -1.5) { break; }' +
        'let yd = mapBayScene3D(yp, &matBay);' +
        'if (yd < 0.025) { hitBay = true; break; }' +
        'tBay = tBay + max(0.06, yd * 0.72);' +
      '}' +
      'if (hitBay && (tBay < waterDist || dir.y >= 0.0)) {' +
        'solidHitDist = tBay; let hpY = ori + dir * tBay; let nY = calcBayNormal3D(hpY);' +
        'let lScY = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
        'var albY = vec3<f32>(0.36, 0.24, 0.14);' +
        'if (matBay > 9.5) {' +
          'let crownY = smoothstep(7.5, 12.0, hpY.y);' +
          'albY = mix(vec3<f32>(0.28, 0.24, 0.18), u.u_envLut[1].rgb, crownY * 0.85);' +
        '} else if (matBay > 6.5 && matBay < 7.5) {' +
          'albY = vec3<f32>(1.0, 0.82, 0.34) * 3.2;' +
        '} else if (matBay > 2.5 && matBay < 3.5) {' +
          'albY = vec3<f32>(0.42, 0.28, 0.16);' +
        '}' +
        'let litY = select(albY * (horSky * 0.36 + sunCol * 0.24 * max(dot(nY, sunDir), 0.0)) * lScY, albY, matBay > 6.5 && matBay < 7.5);' +
        'col = mix(horSky * 0.90, litY, exp(-max(0.0, tBay - 24.0) * (0.008 + u.u_weatherA.z * 0.03)));' +
      '}' +
      '/*W_BAY_MAIN_E*/' +
      '/*W_MAGMA_MAIN_S*/' +
      'let heatRise = u.u_time * (4.2 + abs(u.u_weatherB.y) * 0.15);' +
      'let heatN = fbm(vec2<f32>(wSpX * 6.5, dir.y * 14.0 - heatRise)) - 0.5;' +
      'let skyDirM = normalize(vec3<f32>(dir.x + (sin(dir.y * 48.0 - heatRise + wSpX * 16.0) * 0.0026 + heatN * 0.0045) * smoothstep(0.48, -0.22, dir.y), dir.y, dir.z));' +
      'var magmaBg = getUnifiedSky(skyDirM, sunDir, u.u_timeMode, 1.0, u.u_time, u.u_weatherB.y);' +
      'if (dir.y > 0.005) {' +
        'let hSmk = clamp(dir.y / 0.75, 0.0, 1.0); let smokeWind = u.u_weatherB.y * 0.035 + 0.18;' +
        'let p1X = -0.46 + hSmk * smokeWind; let p2X = 0.38 + hSmk * smokeWind * 1.1;' +
        'let sT1 = fbm(vec2<f32>((wSpX - p1X) * 7.5, dir.y * 6.5 - u.u_time * 0.28));' +
        'let sT2 = fbm(vec2<f32>((wSpX - p2X) * 8.5 + 3.1, dir.y * 7.2 - u.u_time * 0.24));' +
        'let sMask = clamp(smoothstep(0.07 + hSmk * 0.28, 0.02, abs(wSpX - p1X)) * smoothstep(0.26, 0.74, sT1) * 0.90 + smoothstep(0.06 + hSmk * 0.24, 0.02, abs(wSpX - p2X)) * smoothstep(0.28, 0.76, sT2) * 0.82, 0.0, 0.94);' +
        'magmaBg = mix(magmaBg, mix(vec3<f32>(0.035, 0.028, 0.036), vec3<f32>(0.68, 0.18, 0.025), exp(-dir.y * 6.0) * (0.55 + 0.45 * sT1)), sMask);' +
      '}' +
      'magmaBg = applySkyLightning(magmaBg, dir, wSpX, u.u_time * 1.55, true);' +
      'if (dir.y >= 0.0) { col = magmaBg; }' +
      'var tWallM = 4.0; var hitWallM = false;' +
      'if (dir.y < 0.48 && dir.y > -0.45) {' +
        'for (var wm: i32 = 0; wm < 48; wm = wm + 1) {' +
          'let wp = ori + dir * tWallM; if (tWallM > 92.0 || wp.y < -2.2) { break; }' +
          'let dW = wp.y - getCalderaY(wp.xz);' +
          'if (dW < 0.09) { hitWallM = true; break; }' +
          'tWallM = tWallM + max(0.32, dW * 0.56);' +
        '}' +
      '}' +
      'if (hitWallM && tWallM < waterDist) {' +
        'solidHitDist = tWallM; let wp = ori + dir * tWallM;' +
        'let lavaFall = smoothstep(0.76, 0.92, ridgedFbm(vec2<f32>(wp.x * 0.42, wp.y * 0.18 + u.u_time * 0.24))) * smoothstep(14.0, 1.0, wp.y);' +
        'let wallAlb = mix(vec3<f32>(0.035, 0.025, 0.028), vec3<f32>(0.22, 0.06, 0.04), fbm(wp.xz * 0.22 + wp.y * 0.14));' +
        'let wallLit = wallAlb + vec3<f32>(1.0, 0.24, 0.03) * exp(-max(0.0, wp.y) * 0.18) * 0.72 + vec3<f32>(1.0, 0.58, 0.12) * lavaFall * 2.15;' +
        'col = mix(vec3<f32>(0.72, 0.18, 0.04), wallLit, exp(-max(0.0, tWallM - 18.0) * 0.010));' +
      '}' +
      'var tLedgeM = 0.75; var hitLedgeM = false;' +
      'if (dir.y < 0.28 && dir.y > -0.96) {' +
        'for (var lm: i32 = 0; lm < 48; lm = lm + 1) {' +
          'let lp = ori + dir * tLedgeM; if (tLedgeM > 46.0 || lp.y < -1.2) { break; }' +
          'let dL = sdMagmaLedge3D(lp); if (dL < 0.018) { hitLedgeM = true; break; }' +
          'tLedgeM = tLedgeM + max(0.045, dL * 0.84);' +
        '}' +
      '}' +
      'if (hitLedgeM) {' +
        'solidHitDist = tLedgeM; let hpL = ori + dir * tLedgeM; let hnL = calcMagmaLedgeNormal3D(hpL);' +
        'let blkL = voronoiRockBlock(hpL.xz * 0.85 + hpL.y * 0.45);' +
        'let underBounceL = exp(-max(0.0, hpL.y) * 0.75) * max(0.20, 0.72 - hnL.y * 0.52);' +
        'let crackL = smoothstep(0.085, 0.0, blkL.y);' +
        'col = vec3<f32>(0.04, 0.025, 0.025) + vec3<f32>(1.0, 0.28, 0.03) * (underBounceL * 1.15 + crackL * 1.35);' +
      '}' +
      'for (var gi: i32 = 0; gi < 3; gi = gi + 1) {' +
        'let fgi = f32(gi); let gz = 14.0 + fgi * 11.5; let tG = (gz - ori.z) / max(0.15, dir.z);' +
        'if (dir.z > 0.15 && tG > 2.0 && tG < solidHitDist) {' +
          'let gp = ori + dir * tG; let gxCenter = -4.2 + fgi * 5.8 + sin(floor(u.u_time * 0.35 + fgi) * 7.1) * 2.2;' +
          'let gCyc = fract(u.u_time * (0.34 + fgi * 0.06) + fgi * 0.37);' +
          'if (gCyc < 0.72 && gp.y > -0.2 && gp.y < 6.5 && abs(gp.x - gxCenter) < 3.6) {' +
            'let uG = gCyc / 0.72; let jetH = (2.8 + fgi * 0.85 + u.u_waveAmp * 1.45) * 4.0 * uG * (1.0 - uG);' +
            'let plumeG = smoothstep(1.0, 0.12, abs((gp.x - gxCenter) / (0.24 + uG * 1.45))) * smoothstep(jetH + 0.4, 0.0, gp.y) * smoothstep(-0.2, 0.25, gp.y);' +
            'col = mix(col, vec3<f32>(1.0, 0.48, 0.08) * 2.1, clamp(plumeG * 0.55 * (1.0 - uG * 0.45), 0.0, 0.85));' +
          '}' +
        '}' +
      '}' +
      '/*W_MAGMA_MAIN_E*/' +
      '/*W_ABYSS_MAIN_S*/' +
      'if (dir.y >= -0.25 && dir.y < 0.48) {' +
        'let himaSpire = pow(max(0.0, ridgedFbm(vec2<f32>(wSpX * 0.72 + 1.35, 1.2))), 1.55) * 0.24 + pow(max(0.0, ridgedFbm(vec2<f32>(wSpX * 1.65 - 1.85, 2.7))), 1.50) * 0.10;' +
        'let abMtnH = 0.075 + himaSpire;' +
        'if (dir.y < abMtnH) {' +
          'let abElev = clamp((dir.y + 0.08) / max(0.05, abMtnH + 0.08), 0.0, 1.0);' +
          'let abGranite = mix(vec3<f32>(0.12, 0.15, 0.19), vec3<f32>(0.32, 0.36, 0.42), ridgedFbm(vec2<f32>(wSpX * 8.5, dir.y * 26.0)));' +
          'let abForest = mix(vec3<f32>(0.032, 0.115, 0.048), u.u_envLut[1].rgb, 0.55);' +
          'var abAlb = mix(abForest, abGranite, smoothstep(0.28, 0.64, abElev));' +
          'if (u.u_envLut[1].w > 0.5) { abAlb = mix(abAlb, vec3<f32>(0.86, 0.90, 0.96), smoothstep(0.22, 0.52, abElev) * 0.90); }' +
          'let lScA = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
          'col = mix(horSky * 0.96, abAlb * (horSky * 0.45 + sunCol * 0.22) * lScA, 0.65 * (1.0 - u.u_weatherA.z * 0.65));' +
        '}' +
      '}' +
      'var tAb = 2.0; var matAb = 1.0; var hitAb = false;' +
      'for (var ai: i32 = 0; ai < 96; ai = ai + 1) {' +
        'let ap = ori + dir * tAb;' +
        'if (tAb > 125.0 || ap.y < -0.2 || ap.y > 42.0) { break; }' +
        'let ad = mapAbyssScene(ap, &matAb);' +
        'if (ad < 0.035) { hitAb = true; break; }' +
        'tAb = tAb + max(0.08, ad * 0.65);' +
      '}' +
      'if (hitAb && (tAb < waterDist || dir.y >= 0.0)) {' +
        'solidHitDist = tAb; let hpA = ori + dir * tAb; let nA = calcAbyssNormal(hpA);' +
        'let lScA = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
        'let rockAlbA = mix(vec3<f32>(0.22, 0.22, 0.23), vec3<f32>(0.54, 0.52, 0.48), ridgedFbm(hpA.xz * 1.5 - hpA.y * 0.9));' +
        'let mossA = smoothstep(0.35, 1.15, hpA.y) * smoothstep(0.45, 0.85, nA.y);' +
        'let albA = mix(rockAlbA, u.u_envLut[1].rgb, mossA * 0.72);' +
        'let litA = albA * (horSky * 0.34 + sunCol * 0.24 * max(dot(nA, sunDir), 0.0)) * lScA;' +
        'col = mix(horSky * 0.90, litA, exp(-max(0.0, tAb - 28.0) * (0.005 + u.u_weatherA.z * 0.03)));' +
      '}' +
      '/*W_ABYSS_MAIN_E*/' +
      '/*W_SURF_MAIN_S*/' +
      'if (dir.y >= -0.004 && dir.y < 0.16) {' +
        'let mtnSpan = smoothstep(0.58, -0.35, wSpX);' +
        'let farPeak = (0.022 + ridgedFbm(vec2<f32>(wSpX * 1.65 + 2.4, 1.1)) * 0.068) * mtnSpan;' +
        'if (dir.y < farPeak) {' +
          'let lScS = select(1.0, 0.28 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.34);' +
          'col = mix(vec3<f32>(0.18, 0.28, 0.42) * lScS, horSky * 0.98, clamp(0.56 + badSky * 0.32 + u.u_weatherA.z * 0.38, 0.48, 0.96));' +
        '}' +
      '}' +
      'if (dir.y < 0.36 && dir.x > 0.14 && dir.z > 0.08) {' +
        'var tSR = 2.0; var hitSR = false;' +
        'for (var sri: i32 = 0; sri < 36; sri = sri + 1) {' +
          'let spR = ori + dir * tSR; if (tSR > 42.0) { break; }' +
          'let dSR = sdSurfRightRock(spR); if (dSR < 0.03) { hitSR = true; break; }' +
          'tSR = tSR + max(0.08, dSR * 0.85);' +
        '}' +
        'if (hitSR && tSR < waterDist) {' +
          'solidHitDist = tSR; let hpSR = ori + dir * tSR; let nSR = calcSurfRightRockNormal(hpSR);' +
          'let albSR = mix(vec3<f32>(0.22, 0.21, 0.20), vec3<f32>(0.56, 0.53, 0.48), ridgedFbm(vec2<f32>(hpSR.x * 1.8, hpSR.y * 3.4)));' +
          'let lScSR = select(1.0, 0.32 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
          'col = mix(horSky * 0.92, albSR * (horSky * 0.28 + sunCol * 0.24 * max(dot(nSR, sunDir), 0.0)) * lScSR, exp(-max(0.0, tSR - 18.0) * 0.008));' +
        '}' +
      '}' +
      'if (dir.y < -0.001 && waterDist > 1200.0) {' +
        'let tBeach = (ori.y - 0.1) / max(0.001, -dir.y);' +
        'let bpS = ori + dir * tBeach;' +
        'let bakeS = sampleShoreBake(bpS.xz);' +
        'if (bakeS.x < 1.5 && tBeach < 40.0) {' +
          'solidHitDist = min(solidHitDist, tBeach);' +
          'let wetS = smoothstep(2.2, -0.2, -bakeS.x);' +
          'let sandC = mix(vec3<f32>(0.68, 0.62, 0.48), vec3<f32>(0.32, 0.28, 0.22), wetS) * select(1.0, 0.28 * nightMoonMul, u.u_timeMode > 2.5);' +
          'col = sandC * (0.45 + 0.55 * max(dot(vec3<f32>(0.0, 1.0, 0.0), sunDir), 0.0));' +
        '}' +
      '}' +
      '/*W_SURF_MAIN_E*/' +
      '/*W_LSURF_MAIN_S*/' +
      'let isSpringL = (u.u_envLut[2].x > 0.5); let isAutumnL = (u.u_envLut[2].y > 0.5); let isWinterL = (u.u_envLut[1].w > 0.5);' +
      'let lScL = select(1.0, 0.28 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.34);' +
      'let mtnL = evalLakeMountain(azRad, dir.y / max(0.25, length(dir.xz)), sunDir, horSky, badSky, lScL, isSpringL, isAutumnL, isWinterL);' +
      'if (mtnL.a > 0.001 && dir.y >= -0.015) {' +
        'col = mix(col, mtnL.rgb, mtnL.a);' +
      '}' +
      'if (dir.y < -0.002 && waterDist < 1500.0) {' +
        // パン時の遠景山映り込みズレ修正: 真の反射ベクトル rDirL の方位角・仰角を渡す
        'let rDirL = reflect(dir, n);' +
        'let rAz = atan2(rDirL.x, max(1e-4, rDirL.z));' +
        'let rEl = rDirL.y / max(0.25, length(rDirL.xz));' +
        'let mtnRefl = evalLakeMountain(rAz, rEl, sunDir, horSky, badSky, lScL, isSpringL, isAutumnL, isWinterL);' +
        'if (mtnRefl.a > 0.001) {' +
          'col = mix(col, mtnRefl.rgb * 0.86, clamp(mtnRefl.a * fresnel * 0.78, 0.0, 0.65));' +
        '}' +
      '}' +
      '/*W_LSURF_MAIN_E*/' +
      'let sunGlare = pow(max(dot(dir, sunDir), 0.0), 6.0) * (1.0 - badSky * 0.85) * select(0.08, 0.16, u.u_timeMode > 0.5 && u.u_timeMode < 2.5);' +
      'col = max(col + sunCol * 0.24 * sunGlare, vec3<f32>(0.0));' +
      'return vec4<f32>(col, solidHitDist);' +
    '}';

  /* ==========================================================================
   * 4-B. SPOT 0（防波堤・テトラ帯）専用 Stage ① 背景＆水面 (fs_main)
   *      原本 SPOT0_ocean00.txt の全ディテールを無劣化復元
   *      ・テトラ脚 SDF は 48×48×48 事前ベイク距離場 (u_tetraGrid) のトリリニア補間
   *      ・気象パーティクル(ビーム/雨/雪/雷)は Stage ③ オーバーレイへ分離
   * ========================================================================== */
    var SPOT0_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 0.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;@group(0) @binding(5) var u_tetraTex: texture_3d<f32>;' +
    '@group(1) @binding(0) var u_pierT: texture_2d<f32>;@group(1) @binding(1) var u_pierN: texture_2d<f32>;@group(1) @binding(2) var u_pierL: texture_2d<f32>;const LITE0: bool = false;struct VsOut {' +
    '@builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
    'var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));let p = pts[vid];var out: VsOut;out.pos = vec4<f32>(p, 0.0, 1.0);' +
    'out.v_uv = p * 0.5 + 0.5;return out;}const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);fn hash21(p: vec2<f32>) -> f32 {return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);}fn noise(p: vec2<f32>) -> f32 {' +
    'return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).r;}fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).rg;let p2 = OCT_ROT * p;' +
    'let p3 = OCT_ROT * p2;return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.0009765625, 0.0).rg;' +
    'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0);let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0);let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
    'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn rotY3(a: f32) -> mat3x3<f32> {let c = cos(a);let s = sin(a);return mat3x3<f32>(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);}fn rotX3(a: f32) -> mat3x3<f32> {' +
    'let c = cos(a);let s = sin(a);return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);}fn rotZ3(a: f32) -> mat3x3<f32> {let c = cos(a);let s = sin(a);return mat3x3<f32>(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);}' +
    'fn mapSeaCore(p: vec3<f32>, time: f32, amp: f32, detail4: bool) -> f32 {let rawWind = abs(u.u_weatherB.y);let windNorm = clamp(rawWind / 20.0, 0.0, 1.0);let windWaveFloor = pow(max(0.0, windNorm), 1.65) * 1.45;' +
    'let effAmp = max(amp, windWaveFloor);let calmDamp = smoothstep(0.06, 0.42, effAmp);let storm = clamp((effAmp - 0.95) / 2.4, 0.0, 1.0);let isBliz = clamp((u.u_weatherB.x - 1.1) * 1.2, 0.0, 1.0);' +
    'let gustNoise = fbm(vec2<f32>(p.x * 0.014 - time * rawWind * 0.045, p.z * 0.022 + time * 0.08));let gustMult = 1.0 + (gustNoise - 0.45) * 0.42 * windNorm;' +
    'let baseOmega = mix(0.52, select(0.46, 0.72, isBliz > 0.5), storm) * (0.86 + 0.34 * windNorm);let g1 = sin(p.z * 0.019 + time * baseOmega * 0.37 + sin(p.x * 0.013) * 0.9);let g2 = sin(p.z * 0.011 + time * baseOmega * 0.23 + 1.7);' +
    'let setCycle = clamp((g1 * 0.55 + g2 * 0.45) * 0.5 + 0.5, 0.0, 1.0);let waveSet = mix(1.0, mix(0.84 + 0.26 * setCycle, 0.64 + 0.56 * setCycle, storm), calmDamp);' +
    'let shoalBoost = 1.0 + smoothstep(62.0, 11.0, p.z) * (0.14 + storm * 0.52) * calmDamp;let dTetra = max(0.0, p.z - 4.4);let windMod = 0.72 + windNorm * 0.85;let warp = (fbm(p.xz * 0.032) - 0.5) * (2.2 + windNorm * 1.1);' +
    'let ph1 = p.z * 0.135 + p.x * (0.045 + windNorm * 0.035) + warp + time * baseOmega * 1.22;let ph2 = p.z * 0.225 - p.x * (0.085 + windNorm * 0.040) - warp * 0.7 + time * baseOmega * 1.54 + 1.1;' +
    'let ph3 = p.z * 0.068 + p.x * 0.028 + time * baseOmega * 0.82 - 0.6;let steepK = 0.20 + windNorm * 0.14;let troch1 = (sin(ph1) + steepK * sin(2.0 * ph1)) * 0.48;let troch2 = (sin(ph2) + steepK * 0.85 * sin(2.0 * ph2)) * 0.30;' +
    'let troch3 = sin(ph3) * 0.32;let clapotis1 = cos(dTetra * 0.34 + sin(p.x * 0.18) * 0.6) * sin(time * baseOmega * 1.15) * windMod * exp(-dTetra * 0.048);' +
    'let reflRebound = sin(dTetra * 0.26 - time * baseOmega * 0.95) * exp(-dTetra * 0.038);let swellSum = ((troch1 + troch2 + troch3) * 0.78 + clapotis1 * 0.32 + reflRebound * 0.24) * 1.12;' +
    'let smoothCross = sin(p.x * 0.19 + p.z * 0.16 + time * (1.05 + windNorm * 0.5)) * cos(p.x * 0.16 - p.z * 0.21 + time * (0.88 + windNorm * 0.45));' +
    'let crossWeight = (0.04 + isBliz * 0.28 + storm * 0.16 + windNorm * 0.20) * effAmp * calmDamp;' +
    'let tetraBackwash = sin(p.x * 1.45 + sin(p.z * 0.9) * 1.6 - time * 2.4) * cos(p.z * 1.15 + time * 1.85) * exp(-dTetra * 0.14) * (0.04 + effAmp * 0.09) * calmDamp;' +
    'var h = swellSum * (effAmp * 0.86) * waveSet * shoalBoost * gustMult + smoothCross * crossWeight + tetraBackwash - 0.18;if (detail4 && (calmDamp > 0.03 || windNorm > 0.04)) {' +
    'let windAdv = vec2<f32>(-time * rawWind * 0.055, time * (0.28 + rawWind * 0.040));let wUv = vec2<f32>(p.x * 0.62 + u.u_lightB.x * 4.2, p.z * 0.92) + windAdv;' +
    'let smoothChop = fbm(wUv * 0.48) * 0.48 + fbm(OCT_ROT * wUv * 1.18 + vec2<f32>(-time * 0.24, time * 0.18)) * 0.30 + fbm(wUv * 2.45 - vec2<f32>(time * 0.48, -time * 0.36)) * 0.15 + fbm(OCT_ROT * wUv * 4.8 + vec2<f32>(time * 0.75, time * 0.58)) * 0.07;' +
    'let nearReflRip = sin(p.x * 5.8 + cos(p.z * 4.6) * 1.4 - time * 3.1) * cos(p.z * 6.4 + time * 2.6) * exp(-dTetra * 0.22) * 0.014;let chopEnergy = smoothstep(0.02, 0.50, windNorm) * (0.24 + windNorm * 0.95) * gustMult;' +
    'h = h + (smoothChop - 0.50) * min(0.48, max(effAmp, 0.18) * 0.20) * chopEnergy + nearReflRip * calmDamp;}return p.y - h;}fn mapLow(p: vec3<f32>, time: f32, amp: f32) -> f32 {return mapSeaCore(p, time, amp, false);}' +
    'fn mapHigh(p: vec3<f32>, time: f32, amp: f32) -> f32 {return mapSeaCore(p, time, amp, true);}fn getSeaNormal(p: vec3<f32>, eps: f32, time: f32, amp: f32) -> vec3<f32> {if (LITE0) {let h0 = mapHigh(p, time, amp);' +
    'let dx1 = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - h0;let dz1 = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - h0;return normalize(vec3<f32>(dx1, eps, dz1));}' +
    'let dx = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - mapHigh(vec3<f32>(p.x - eps, p.y, p.z), time, amp);let dz = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - mapHigh(vec3<f32>(p.x, p.y, p.z - eps), time, amp);' +
    'return normalize(vec3<f32>(dx, 2.0 * eps, dz));}fn seaBound(amp: f32) -> f32 {let wN = clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0);let eA = max(amp, pow(max(0.0, wN), 1.65) * 1.45);let st = clamp((eA - 0.95) / 2.4, 0.0, 1.0);' +
    'return 1.55 * eA * (1.0 + 0.25 * wN) * (1.14 + st * 0.52) + 0.06 + 0.10 * wN;}fn raymarchSea(ori: vec3<f32>, dir: vec3<f32>, time: f32, amp: f32, pOut: ptr<function, vec3<f32>>) -> f32 {let hOri = mapLow(ori, time, amp);' +
    'let mOri = select(ori, vec3<f32>(ori.x, ori.y + (0.65 - hOri), ori.z), hOri < 0.65);let topY = seaBound(amp) - 0.18;var t = 0.5;if (mOri.y > topY) {if (dir.y > -0.0012) {*pOut = mOri + dir * 1550.0;return 1550.0;}' +
    't = max(0.5, (mOri.y - topY) / (-dir.y));}if (t >= 1550.0) {*pOut = mOri + dir * 1550.0;return 1550.0;}var prevT = t;var hitSea = false;let marchSteps = select(140, 72, LITE0);for (var i: i32 = 0;i < marchSteps;i = i + 1) {' +
    't = t + max(select(0.22, 0.34, LITE0), t * select(0.038, 0.066, LITE0));if (t > 1550.0) {break;}if (mapLow(mOri + dir * t, time, amp) <= 0.0) {hitSea = true;break;}prevT = t;}if (!hitSea) {if (LITE0 && dir.y < -0.0012) {' +
    'let tPlane = clamp((mOri.y + 0.18) / (-dir.y), prevT, 1550.0);*pOut = mOri + dir * tPlane;return tPlane;}*pOut = mOri + dir * 1550.0;return 1550.0;}var tLo = prevT;var tHi = t;var hLo = mapHigh(mOri + dir * tLo, time, amp);' +
    'var hHi = mapHigh(mOri + dir * tHi, time, amp);if (hLo <= 0.0) {tHi = tLo;hHi = hLo;tLo = max(0.5, tLo - max(0.22, tLo * 0.038));hLo = mapHigh(mOri + dir * tLo, time, amp);}if (hHi > 0.0) {tLo = tHi;hLo = hHi;' +
    'tHi = tHi + max(0.22, tHi * 0.038);hHi = mapHigh(mOri + dir * tHi, time, amp);}let refSteps = select(4, 2, LITE0);for (var j: i32 = 0;j < refSteps;j = j + 1) {' +
    'let tMid = mix(tLo, tHi, clamp(hLo / max(1e-5, hLo - hHi), 0.06, 0.94));let hMid = mapHigh(mOri + dir * tMid, time, amp);if (hMid <= 0.0) {tHi = tMid;hHi = hMid;}else {tLo = tMid;hLo = hMid;}}' +
    'let tBest = mix(tLo, tHi, clamp(hLo / max(1e-5, hLo - hHi), 0.0, 1.0));*pOut = mOri + dir * tBest;return max(0.65, tBest);}fn sminTetra(a: f32, b: f32, k: f32) -> f32 {let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);' +
    'return mix(b, a, h) - k * h * (1.0 - h);}fn sdCone2D(r: f32, h: f32, len: f32, r1: f32, r2: f32, bevel: f32) -> f32 {let halfH = len * 0.5;let q = vec2<f32>(r, h - halfH);let k1 = vec2<f32>(r2, halfH);' +
    'let k2 = vec2<f32>(r2 - r1, 2.0 * halfH);let ca = vec2<f32>(q.x - min(q.x, select(r2, r1, q.y < 0.0)), abs(q.y) - halfH);let cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / max(1e-5, dot(k2, k2)), 0.0, 1.0);' +
    'let s = select(1.0, -1.0, cb.x < 0.0 && ca.y < 0.0);return s * sqrt(min(dot(ca, ca), dot(cb, cb))) - bevel;}fn sdPhotoLeg(p: vec3<f32>, dir: vec3<f32>) -> f32 {let h = dot(p, dir);let q = p - dir * h;' +
    'var ax = vec3<f32>(0.0, 1.0, 0.0);if (abs(dir.y) > 0.9) {ax = vec3<f32>(0.0, 0.0, -1.0);}let uV = normalize(cross(dir, ax));let vV = cross(uV, dir);let qu = dot(q, uV);let qv = dot(q, vV);' +
    'let rimNoise = (fbm(vec2<f32>(qu * 20.0, qv * 20.0)) - 0.5) * 0.018;let pourFace = (fbm(vec2<f32>(qu * 14.0 + 3.1, qv * 14.0 - 1.7)) - 0.5) * 0.012 * smoothstep(1.06, 1.16, h);' +
    'let dCone = sdCone2D(length(q) + rimNoise * smoothstep(0.98, 1.16, h), h, 1.18, 0.50, 0.268, 0.022);let dTip = h - 1.162 + pourFace + rimNoise * 0.40;let dChamfer = (dCone + dTip) * 0.70710678 + 0.016;' +
    'return max(max(dCone, dTip), dChamfer);}fn sampleTetraGrid(p: vec3<f32>) -> f32 {let uvw = clamp((p + vec3<f32>(1.7)) * 0.29411765, vec3<f32>(0.0), vec3<f32>(1.0)) * 0.984375 + vec3<f32>(0.0078125);' +
    'return textureSampleLevel(u_tetraTex, u_noiseSamp, uvw, 0.0).r;}fn tetraExact(pw: vec3<f32>) -> f32 {let p = pw / 1.34;let d0 = sdPhotoLeg(p, vec3<f32>(0.0, 1.0, 0.0));' +
    'let d1 = sdPhotoLeg(p, vec3<f32>(0.0, -0.33333334, -0.94280904));let d2 = sdPhotoLeg(p, vec3<f32>(0.81649658, -0.33333334, 0.47140452));let d3 = sdPhotoLeg(p, vec3<f32>(-0.81649658, -0.33333334, 0.47140452));' +
    'return sminTetra(sminTetra(d0, d1, 0.095), sminTetra(d2, d3, 0.095), 0.095) * 1.139;}var<private> g_shade: bool = false;var<private> g_tc: vec3<f32> = vec3<f32>(0.0);' +
    'var<private> g_tr: mat3x3<f32> = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);fn mapBreakwaterScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;' +
    'let deckJoint = smoothstep(0.024, 0.0, abs(fract(p.x * 0.50) - 0.5)) * 0.015;let longJoint = smoothstep(0.018, 0.0, abs(p.z - 1.85)) * 0.008 * step(1.75, p.y);' +
    'var dWall = max(abs(p.y - 0.10) - 1.72, max(abs(p.x) - 22.0, p.z - 3.02)) + deckJoint + longJoint;dWall = max(dWall, 0.25 - p.z);let qCurb = abs(p - vec3<f32>(0.0, 1.89, 2.90)) - vec3<f32>(22.0, 0.09, 0.14);' +
    'let dCurb = length(max(qCurb, vec3<f32>(0.0))) + min(max(qCurb.x, max(qCurb.y, qCurb.z)), 0.0) - 0.018 + deckJoint;let drainCellX = fract((p.x + 1.0) * 0.25) - 0.5;' +
    'let dDrain = length(max(abs(vec3<f32>(drainCellX * 4.0, p.y - 1.83, p.z - 2.90)) - vec3<f32>(0.11, 0.045, 0.24), vec3<f32>(0.0))) - 0.01;dWall = min(dWall, max(dCurb, -dDrain));' +
    'let dBox = max(max(abs(p.x) - 24.0, abs(p.y - 0.525) - 3.125), abs(p.z - 4.60) - 4.40);if (dBox > 0.65) {return min(dWall, dBox);}var dTetra = 99.0;var bakedAoBest = 1.0;let pitch = 2.08;{' +
    'let dLay = max(abs(p.y - (1.34)) - 1.76, abs(p.z - 4.58) - 1.82);if (!g_shade && dLay > 0.12) {dTetra = min(dTetra, dLay);}else if (!g_shade || (abs(p.z - 4.58) < 1.82 && p.y > 1.34 - 1.9)) {' +
    'dTetra = select(min(dTetra, 1.28), dTetra, g_shade);let cell0 = floor(p.x / pitch);for (var dx: i32 = -1;dx <= 1;dx = dx + 1) {let cid = cell0 + f32(dx);let dX = abs(p.x - (cid + 0.5) * pitch) - 1.82;if (!g_shade && dX > 0.60) {' +
    'dTetra = min(dTetra, dX);continue;}let ra = hash21(vec2<f32>(cid, 8.9));let rb = hash21(vec2<f32>(cid, 12.1));let rc = hash21(vec2<f32>(cid, 15.7));' +
    'let c = vec3<f32>((cid + 0.5) * pitch + (ra - 0.5) * 0.34, 1.34 + (rb - 0.5) * 0.28, 4.58 + (rc - 0.5) * 0.36);let dp = p - c;let dC = length(dp) - 1.62;if (dC > 0.60) {dTetra = min(dTetra, select(dC, dC + 0.039, g_shade));' +
    'continue;}let tilt = select(0.18, 0.96, fract(cid * 0.5) > 0.25) + (rb - 0.5) * 0.34;let rot = rotY3(ra * 6.283185 + cid * 2.094) * rotX3(tilt) * rotZ3((rc - 0.5) * 0.65);let q = rot * dp / 1.34;' +
    'let dq = sampleTetraGrid(q) * 1.139;if (dq < dTetra) {dTetra = dq;bakedAoBest = clamp(length(q) * 1.12, 0.20, 1.0);g_tc = c;g_tr = rot;}}}}{let dLay = max(abs(p.y - (0.32)) - 1.76, abs(p.z - 6.02) - 1.82);' +
    'if (!g_shade && dLay > 0.12) {dTetra = min(dTetra, dLay);}else if (!g_shade || (abs(p.z - 6.02) < 1.82 && p.y > 0.32 - 1.9)) {dTetra = select(min(dTetra, 1.28), dTetra, g_shade);let cell0 = floor((p.x + pitch * 0.5) / pitch);' +
    'for (var dx: i32 = -1;dx <= 1;dx = dx + 1) {let cid = cell0 + f32(dx);let dX = abs(p.x - cid * pitch) - 1.82;if (!g_shade && dX > 0.60) {dTetra = min(dTetra, dX);continue;}let ra = hash21(vec2<f32>(cid, 1.7));' +
    'let rb = hash21(vec2<f32>(cid, 4.3));let rc = hash21(vec2<f32>(cid, 6.9));let c = vec3<f32>(cid * pitch + (ra - 0.5) * 0.36, 0.32 + (rb - 0.5) * 0.26, 6.02 + (rc - 0.5) * 0.38);let dp = p - c;let dC = length(dp) - 1.62;' +
    'if (dC > 0.60) {dTetra = min(dTetra, select(dC, dC + 0.039, g_shade));continue;}let tilt = select(0.22, 1.04, fract((cid + 1.0) * 0.5) > 0.25) + (rb - 0.5) * 0.36;' +
    'let rot = rotY3(ra * 6.283185 + cid * 2.094) * rotX3(tilt) * rotZ3((rc - 0.5) * 0.70);let q = rot * dp / 1.34;let dq = sampleTetraGrid(q) * 1.139;if (dq < dTetra) {dTetra = dq;bakedAoBest = clamp(length(q) * 1.12, 0.20, 1.0);' +
    'g_tc = c;g_tr = rot;}}}}{let dLay = max(abs(p.y - (-0.66)) - 1.76, abs(p.z - 7.48) - 1.82);if (!g_shade && dLay > 0.12) {dTetra = min(dTetra, dLay);}else if (!g_shade || (abs(p.z - 7.48) < 1.82 && p.y > -0.66 - 1.9)) {' +
    'dTetra = select(min(dTetra, 1.28), dTetra, g_shade);let cell0 = floor((p.x + 0.25) / pitch);for (var dx: i32 = -1;dx <= 1;dx = dx + 1) {let cid = cell0 + f32(dx);let dX = abs(p.x - (cid + 0.25) * pitch) - 1.82;' +
    'if (!g_shade && dX > 0.60) {dTetra = min(dTetra, dX);continue;}let ra = hash21(vec2<f32>(cid, 19.3));let rb = hash21(vec2<f32>(cid, 23.7));let rc = hash21(vec2<f32>(cid, 29.1));' +
    'let c = vec3<f32>((cid + 0.25) * pitch + (ra - 0.5) * 0.38, -0.66 + (rb - 0.5) * 0.24, 7.48 + (rc - 0.5) * 0.40);let dp = p - c;let dC = length(dp) - 1.62;if (dC > 0.60) {dTetra = min(dTetra, select(dC, dC + 0.039, g_shade));' +
    'continue;}let tilt = select(0.16, 1.08, fract(cid * 0.5) > 0.25) + (rb - 0.5) * 0.36;let rot = rotY3(ra * 6.283185 + cid * 2.094) * rotX3(tilt) * rotZ3((rc - 0.5) * 0.68);let q = rot * dp / 1.34;' +
    'let dq = sampleTetraGrid(q) * 1.139;if (dq < dTetra) {dTetra = dq;bakedAoBest = clamp(length(q) * 1.12, 0.20, 1.0);g_tc = c;g_tr = rot;}}}}var dRubble = 99.0;if (p.y < 0.25 && p.z > 3.2 && p.z < 9.2) {' +
    'let rWave = ridgedFbm(p.xz * 2.2) * 0.34 + fbm(p.xz * 5.5) * 0.14;dRubble = p.y - (-0.68 + (p.z - 3.5) * -0.11 + rWave);}else if (!g_shade && p.z > 3.2 && p.z < 9.2) {dTetra = min(dTetra, p.y - 0.10);}' +
    'if (dTetra < dWall && dTetra < dRubble) {*matId = 2.0 + clamp(1.0 - bakedAoBest, 0.0, 0.95);return dTetra;}if (dRubble < dWall) {*matId = 3.0;return dRubble;}return dWall;}' +
    'fn calcBreakwaterNormal(p: vec3<f32>, matId: f32) -> vec3<f32> {var m = 0.0;let e = 0.0025;let k1 = vec3<f32>(1.0, -1.0, -1.0);let k2 = vec3<f32>(-1.0, -1.0, 1.0);let k3 = vec3<f32>(-1.0, 1.0, -1.0);' +
    'let k4 = vec3<f32>(1.0, 1.0, 1.0);if (matId >= 2.0 && matId < 2.99) {let c = g_tc;let r = g_tr;' +
    'return normalize(k1 * tetraExact(r * (p + k1 * e - c)) + k2 * tetraExact(r * (p + k2 * e - c)) + k3 * tetraExact(r * (p + k3 * e - c)) + k4 * tetraExact(r * (p + k4 * e - c)));}' +
    'return normalize(k1 * mapBreakwaterScene(p + k1 * e, &m) + k2 * mapBreakwaterScene(p + k2 * e, &m) + k3 * mapBreakwaterScene(p + k3 * e, &m) + k4 * mapBreakwaterScene(p + k4 * e, &m));}' +
    'fn calcBreakwaterAO(p: vec3<f32>, n: vec3<f32>, matId: f32) -> f32 {let crotchCrevice = select(0.0, fract(matId), matId >= 2.0);var occ = crotchCrevice * 0.55;var sca = 1.0;var m = 0.0;for (var i: i32 = 1;i <= 5;i = i + 1) {' +
    'let hr = 0.07 + 0.20 * f32(i);occ = occ + max(0.0, hr - mapBreakwaterScene(p + n * hr, &m)) * sca * 0.98;sca = sca * 0.65;}return clamp(1.0 - occ, 0.08, 1.0);}fn calcBreakwaterShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {' +
    'var res = 1.0;var t = 0.22;var m = 0.0;for (var i: i32 = 0;i < 7;i = i + 1) {let h = mapBreakwaterScene(ro + rd * t, &m);res = min(res, 2.8 * h / t);t = t + clamp(h, 0.22, 0.90);if (res < 0.10 || t > 5.2) {break;}}' +
    'return clamp(0.42 + 0.58 * res, 0.42, 1.0);}struct PierHit {hit: bool, t: f32, mat: f32, ao: f32, shd: f32, n: vec3<f32> };fn resolvePier(ori: vec3<f32>, dir: vec3<f32>, uvY: f32, sunDir: vec3<f32>) -> PierHit {var o: PierHit;' +
    'o.hit = false;o.t = 1.20;o.mat = 0.0;o.ao = 1.0;o.shd = 1.0;o.n = vec3<f32>(0.0, 1.0, 0.0);if (dir.y >= 0.0005 || uvY >= 0.92 || dir.z <= 0.04) {return o;}' +
    'let invBwD = 1.0 / select(dir, vec3<f32>(1e-5), abs(dir) < vec3<f32>(1e-5));let bwT1 = (vec3<f32>(-24.0, -3.5, 0.25) - ori) * invBwD;let bwT2 = (vec3<f32>(24.0, 3.65, 10.6) - ori) * invBwD;' +
    'let bwNear = max(max(min(bwT1.x, bwT2.x), min(bwT1.y, bwT2.y)), min(bwT1.z, bwT2.z));let bwFar = min(min(max(bwT1.x, bwT2.x), max(bwT1.y, bwT2.y)), max(bwT1.z, bwT2.z));var t = max(0.35, bwNear);let maxT = min(20.5, bwFar);' +
    'var m = 0.0;let maxI = select(128, 72, LITE0);let thr = select(0.0015, 0.004, LITE0);for (var i: i32 = 0;i < maxI;i = i + 1) {if (t > maxT) {break;}let d = mapBreakwaterScene(ori + dir * t, &m);' +
    'if (d < select(thr, 0.012, m >= 2.0 && m < 2.99)) {if (m >= 2.0 && m < 2.99) {let c = g_tc;let r = g_tr;var de = 1.0;for (var k: i32 = 0;k < 4;k = k + 1) {de = tetraExact(r * (ori + dir * t - c));t = t + clamp(de, -0.06, 0.06);' +
    'if (abs(de) < 0.0012) {break;}}if (de > 0.010) {t = t + 0.012;continue;}}else {t = t + d;}o.hit = true;break;}t = t + max(select(0.006, 0.014, LITE0), d * select(0.80, 0.92, LITE0));}if (!o.hit) {return o;}let hp = ori + dir * t;' +
    'o.t = t;o.mat = m;o.n = calcBreakwaterNormal(hp, m);g_shade = true;o.ao = calcBreakwaterAO(hp, o.n, m);o.shd = calcBreakwaterShadow(hp + o.n * 0.035, sunDir);g_shade = false;return o;}' +
    'fn ggxSpecBw(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0);let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001);' +
    'let vDotH = max(dot(v, h), 0.0);let a = rough * rough;let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;let dTerm = a2 / (3.14159265 * denom * denom + 1e-5);let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
    'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));let fTerm = f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0);return (dTerm * gTerm * fTerm) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;}' +
    'fn gravelAggregateBw(uv: vec2<f32>) -> vec3<f32> {let n = floor(uv);let f = fract(uv);var d1 = 8.0;var d2 = 8.0;var idBest = 0.0;for (var j: i32 = -1;j <= 1;j = j + 1) {for (var i: i32 = -1;i <= 1;i = i + 1) {' +
    'let g = vec2<f32>(f32(i), f32(j));let c = n + g;let rnd = hash21(c + vec2<f32>(3.7, 9.1));let o = vec2<f32>(hash21(c + vec2<f32>(1.3, 5.7)), hash21(c + vec2<f32>(8.2, 2.4))) * 0.72 + 0.14;let r = g + o - f;let d = dot(r, r);' +
    'if (d < d1) {d2 = d1;d1 = d;idBest = rnd;}else if (d < d2) {d2 = d;}}}let r1 = sqrt(max(0.0, d1));let edge = smoothstep(0.02, 0.16, sqrt(max(0.0, d2)) - r1);return vec3<f32>(smoothstep(0.52, 0.08, r1) * edge, idBest, edge);}' +
    'fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32, simpleMode: bool) -> vec3<f32> {let y = max(e.y, 0.0);let isSnowW = (u.u_weatherB.x > 0.5);' +
    'var zenith = vec3<f32>(0.032, 0.155, 0.485);var horizon = vec3<f32>(0.46, 0.72, 0.92);var sunCol = vec3<f32>(1.08, 0.96, 0.80);let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);' +
    'let moonNightLum = select(0.0, pow(max(0.0, moonNightIllum), 2.1), moonNightIllum > 1e-4);if (timeMode > 2.5) {let skyMoonK = mix(0.12, 0.72, moonNightLum);' +
    'zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);' +
    'sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);}else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32);horizon = vec3<f32>(1.12, 0.44, 0.12);sunCol = vec3<f32>(1.15, 0.54, 0.18);}' +
    'else if (timeMode > 0.5) {zenith = vec3<f32>(0.075, 0.245, 0.62);horizon = vec3<f32>(1.08, 0.66, 0.36);sunCol = vec3<f32>(1.10, 0.80, 0.52);}if (isSnowW && timeMode < 2.5) {zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75);' +
    'horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80);}let optRay = 1.0 - exp(-y * 4.8);var midSky = mix(horizon, zenith, 0.46);if (timeMode > 0.5 && timeMode <= 2.5) {' +
    'let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));}' +
    'var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0);let mieForward = pow(max(0.0, sDot), 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;' +
    'let marineHaze = exp(-y * 22.0) * (1.0 - badSky * 0.55);sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), marineHaze * 0.18);if (timeMode <= 2.5) {' +
    'let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);let sunCorona = (pow(max(0.0, sDot), 16.0) * 0.14 + pow(max(0.0, sDot), 140.0) * 0.55 + pow(max(0.0, sDot), 900.0) * 2.2) * (1.0 - badSky * 0.92);' +
    'sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);}else {let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
    'let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);' +
    'let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0;let cell1 = floor(starGrid1);let rnd1 = hash21(cell1);' +
    'let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7;' +
    'let cell2 = floor(starGrid2);let rnd2 = hash21(cell2);let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);let starTemp = fract(rnd1 * 37.3 + rnd2 * 19.1);' +
    'let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, starTemp));let starTwinkle = 0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2);' +
    'let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * starTwinkle * starElev;}if (e.y > 0.012) {' +
    'let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;if (!simpleMode) {' +
    'let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'let cirrusCol = select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5);sky = mix(sky, cirrusCol, cirrusWisp * 0.26);}let nBase = fbm(cUv * 2.2);' +
    'var clDensity = nBase;var clSunSample = nBase;if (!simpleMode) {let nBillow = ridgedFbm(cUv * 3.9);let nFine = fbm(OCT_ROT * cUv * 7.5);clDensity = nBase * 0.64 + nBillow * 0.26 + nFine * 0.10;' +
    'let sunStepUv = cUv + sunDir.xz * 0.045;clSunSample = fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32;}let clTrans = exp(-max(0.0, clSunSample - clDensity + 0.18) * 4.2);' +
    'let rimThin = smoothstep(0.78, 0.42, clDensity);let silverLining = (pow(max(0.0, sDot), 5.0) * 0.42 + pow(max(0.0, sDot), 24.0) * 0.85) * rimThin;' +
    'let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);let baseHeightGrad = smoothstep(0.45, 0.82, clDensity);' +
    'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
    'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5)) * (1.0 - baseHeightGrad * 0.24);if (timeMode > 2.5) {clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum;' +
    'clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum;}var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + (1.0 - baseHeightGrad) * 0.28, 0.0, 1.0));if (badSky > 0.1) {' +
    'clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92);}sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));}' +
    'var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) {overcastBase = vec3<f32>(0.025, 0.04, 0.07);}sky = mix(sky, overcastBase, badSky * 0.78);' +
    'let pureFogSky0 = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);if (pureFogSky0 > 0.05) {let fogAmt = clamp(pureFogSky0, 0.0, 1.0);let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));' +
    'let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));let sunGlowFog = (pow(max(0.0, sDot), 4.0) * 0.18 + pow(max(0.0, sDot), 16.0) * 0.14) * (1.0 - fogAmt * 0.45);' +
    'var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;if (timeMode > 1.5 && timeMode <= 2.5) {fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;}else if (timeMode > 2.5) {' +
    'fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4;}sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));}return sky;}' +
    'fn ggxSeaSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0);let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001);' +
    'let vDotH = max(dot(v, h), 0.0);let a = rough * rough;let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;let dTerm = a2 / (3.14159265 * denom * denom + 1e-6);let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
    'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));let fTerm = f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0);return (dTerm * gTerm * fTerm) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;}' +
    '@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));' +
    'let pureFog0 = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);let seaCond0 = u.u_skyTwilight.w;' +
    'let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + pureFog0 * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);let isSpringS = (abs(u.u_season - 0.0) < 0.2);' +
    'let isSummerS = (abs(u.u_season - 1.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);let isWinterS = (abs(u.u_season - 3.0) < 0.2);' +
    'let seasonSunY = select(select(select(0.30, 0.25, isAutumnS), 0.21, isWinterS), 0.36, isSummerS);let seasonSunX = select(select(0.32, 0.28, isSummerS), 0.36, isWinterS);' +
    'var sunDir = normalize(vec3<f32>(seasonSunX, seasonSunY, 0.90));let summerBoost = select(1.14, 1.48, isSummerS);var sunCol = select(vec3<f32>(4.60, 4.30, 3.80), vec3<f32>(4.20, 4.05, 3.85), isWinterS) * summerBoost;' +
    'let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);' +
    'let nightMoonMul = select(1.0, 0.09 + 0.58 * moonBrightNight, u.u_timeMode > 2.5);if (u.u_timeMode > 2.5) {sunDir = normalize(vec3<f32>(-0.22, 0.26, 0.94));sunCol = vec3<f32>(0.62, 0.72, 0.92) * (0.06 + 0.68 * moonBrightNight);}' +
    'else if (u.u_timeMode > 1.5) {sunDir = normalize(vec3<f32>(-0.30, 0.13, 0.94));sunCol = vec3<f32>(3.45, 1.52, 0.48);}else if (u.u_timeMode > 0.5) {sunDir = normalize(vec3<f32>(0.28, 0.15, 0.95));' +
    'sunCol = vec3<f32>(3.05, 2.18, 1.38);}let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;let fovScale = u.u_camPosFov.w;let eyeRad2 = dot(sp, sp);let spEye = sp * (1.0 - 0.042 * eyeRad2);' +
    'let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);let syPan = sin(camPanYaw);' +
    'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let hlPower = max(0.0, u.u_hlWorld.w);let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);' +
    'let hlAim = normalize(vec3<f32>(syPan, basePitch - 0.03, cyPan));let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;var solidHitDist = 1550.0;let wSpX = (dir.x / max(0.28, dir.z)) * 2.6143791;' +
    'var col = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, false);let horSky = getUnifiedSky(vec3<f32>(dir.x, 0.002, dir.z), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, true);' +
    'if (dir.y >= -0.005 && dir.y < 0.34 && wSpX > -0.45 && wSpX < 4.50) {let pxCover = max(0.00085, 1.35 / max(u.u_res.y, 1.0));let mtnX = wSpX * 2.6 + 1.0;' +
    'let mtnFade = smoothstep(-0.45, -0.16, wSpX) * (1.0 - smoothstep(2.40, 4.50, wSpX));let farRidge = fbm(vec2<f32>(mtnX * 1.15 + 3.2, 1.8)) * 0.62 + ridgedFbm(vec2<f32>(mtnX * 2.2, 4.4)) * 0.38;' +
    'let farMtnH = (0.015 + farRidge * 0.040) * mtnFade;if (dir.y < farMtnH) {let fSlope = clamp((farMtnH - dir.y) / max(0.002, farMtnH), 0.0, 1.0);var fCol = mix(vec3<f32>(0.26, 0.35, 0.48), vec3<f32>(0.18, 0.26, 0.38), fSlope);' +
    'if (u.u_timeMode > 2.5) {fCol = fCol * 0.14 * nightMoonMul;}col = mix(fCol, horSky * 0.97, clamp(0.74 + badSky * 0.22 + u.u_weatherA.z * 0.22, 0.68, 0.99));}' +
    'let mtnRidge = fbm(vec2<f32>(mtnX * 1.45, 2.4)) * 0.65 + ridgedFbm(vec2<f32>(mtnX * 2.8, 5.1)) * 0.35;let mtnH = (0.009 + mtnRidge * 0.028) * mtnFade;if (dir.y < mtnH) {' +
    'let mtnSlope = clamp((mtnH - dir.y) / max(0.002, mtnH), 0.0, 1.0);let ridgeShade = 0.72 + 0.28 * fbm(vec2<f32>(mtnX * 9.0, dir.y * 160.0)) + 0.18 * max(sunDir.x, 0.0);' +
    'var mtnCol = mix(vec3<f32>(0.19, 0.28, 0.36), vec3<f32>(0.12, 0.19, 0.26), mtnSlope) * ridgeShade;if (u.u_timeMode > 2.5) {mtnCol = mtnCol * 0.16 * nightMoonMul;}' +
    'col = mix(mtnCol, horSky * 0.96, clamp(0.58 + badSky * 0.28 + u.u_weatherA.z * 0.32, 0.50, 0.98));}let towerDx = wSpX - 0.015;' +
    'let towerTier = select(select(select(0.042, 0.034, dir.y > 0.115), 0.024, dir.y > 0.195), 0.0032, dir.y > 0.268);let crownSlant = 0.268 + towerDx * 0.44;' +
    'let inTowerBody = (abs(towerDx) < towerTier && dir.y >= -0.003 && dir.y < crownSlant);let inSpire = (abs(towerDx) < max(0.0022, pxCover * 1.6) && dir.y >= crownSlant && dir.y < 0.312);let inTower = (inTowerBody || inSpire);' +
    'let citySeed = floor((wSpX + 0.14) * 60.0);let cityH = 0.020 + hash21(vec2<f32>(citySeed, 3.1)) * 0.044;let cityMask = (wSpX > -0.14 && wSpX < 0.42 && dir.y >= -0.003 && dir.y < cityH && fract((wSpX + 0.14) * 60.0) < 0.88);' +
    'if (inTower || cityMask) {let floorGrid = fract(dir.y * 210.0);let winBand = smoothstep(0.20, 0.70, floorGrid) * smoothstep(0.15, 0.85, fract(wSpX * 240.0));let mullion = smoothstep(0.20, 0.04, abs(fract(wSpX * 120.0) - 0.5));' +
    'let facetLit = smoothstep(-towerTier * 0.4, towerTier * 0.85, towerDx);let sunEdge = select(0.0, smoothstep(towerTier * 0.78, towerTier, towerDx) * 0.45, inTowerBody);' +
    'let skyUpRefl = getUnifiedSky(normalize(vec3<f32>(towerDx * 12.0, 0.28, -0.9)), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, LITE0);' +
    'let glassRefl = mix(vec3<f32>(0.12, 0.22, 0.36), skyUpRefl * 0.90 + vec3<f32>(0.16), 0.65);var bldCol = mix(vec3<f32>(0.16, 0.22, 0.31), glassRefl, facetLit * 0.68 + winBand * 0.32) + vec3<f32>(sunEdge);' +
    'bldCol = mix(bldCol, vec3<f32>(0.11, 0.15, 0.21), mullion * 0.58);if (inSpire) {bldCol = vec3<f32>(0.84, 0.87, 0.92);}if (dir.y < 0.0065) {bldCol = vec3<f32>(0.11, 0.14, 0.18);}if (u.u_timeMode <= 2.5) {' +
    'let paneGlint = step(0.88, hash21(vec2<f32>(floor(wSpX * 240.0), floor(dir.y * 210.0)))) * winBand * (1.0 - badSky * 0.85);bldCol = bldCol + sunCol * paneGlint * select(0.22, 0.48, u.u_timeMode > 0.5);}if (u.u_timeMode > 1.5) {' +
    'let floorRow = floor(dir.y * 210.0);let officeBand = step(0.44, hash21(vec2<f32>(floorRow, select(citySeed, 7.7, inTower))));let roomLit = step(0.26, hash21(vec2<f32>(floor(wSpX * 230.0), floorRow))) * officeBand * winBand;' +
    'bldCol = bldCol * select(0.52, 0.13 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.86, 0.56) * roomLit * 1.05;if (inTower && dir.y > 0.265 && sin(u.u_time * 3.8) > 0.15) {bldCol = vec3<f32>(1.0, 0.16, 0.12) * 2.6;}}' +
    'let atmBlue = select(vec3<f32>(0.34, 0.54, 0.78), vec3<f32>(0.015, 0.028, 0.055) * nightMoonMul, u.u_timeMode > 2.5);let structHazeCol = mix(atmBlue, horSky * 0.68, 0.35 + badSky * 0.45);let baseHaze = select(0.08, 0.03, inTower);' +
    'col = mix(bldCol, structHazeCol, clamp(baseHaze + badSky * 0.42 + u.u_weatherA.z * 0.62, 0.03, 0.96));}if (wSpX > -0.15 && wSpX < 0.42 && dir.y >= -0.003 && dir.y < 0.015) {let whSeed = floor((wSpX + 0.15) * 44.0);' +
    'let whH = 0.007 + hash21(vec2<f32>(whSeed, 8.4)) * 0.007;let inSeawall = (dir.y < 0.0038);let inWarehouse = (dir.y >= 0.0038 && dir.y < whH && fract((wSpX + 0.15) * 44.0) < 0.82);if (inSeawall || inWarehouse) {' +
    'var portCol = select(vec3<f32>(0.44, 0.49, 0.55), vec3<f32>(0.68, 0.71, 0.74), inSeawall);if (dir.y < 0.0012) {portCol = vec3<f32>(0.10, 0.13, 0.16);}if (u.u_timeMode > 1.5) {' +
    'let portLamp = smoothstep(0.18, 0.0, abs(fract(wSpX * 52.0) - 0.5)) * step(abs(dir.y - 0.0044), 0.0009);portCol = portCol * select(0.55, 0.15 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.86, 0.54) * portLamp * 1.4;}' +
    'let atmBlueP = select(vec3<f32>(0.42, 0.62, 0.84), vec3<f32>(0.015, 0.028, 0.055) * nightMoonMul, u.u_timeMode > 2.5);' +
    'col = mix(portCol, mix(atmBlueP, horSky * 0.72, 0.45 + badSky * 0.45), clamp(0.12 + badSky * 0.48 + u.u_weatherA.z * 0.62, 0.10, 0.96));}}if (wSpX > 0.06 && wSpX < 4.50 && dir.y >= -0.004 && dir.y < 0.082) {' +
    'let spanU = clamp((wSpX - 0.22) / 0.62, 0.0, 1.0);let mainSpan = sin(spanU * 3.14159265);let subLobe = 0.72 + 0.28 * abs(sin(spanU * 3.14159265 * 3.0));let trussEnv = mainSpan * subLobe;let deckY = 0.021 + mainSpan * 0.0085;' +
    'let trussTopY = deckY + trussEnv * 0.022;let pierFreq = 11.5;let pierCell = fract((wSpX - 0.06) * pierFreq) - 0.5;let haunch = smoothstep(deckY - 0.0065, deckY, dir.y) * 0.075;' +
    'let footing = smoothstep(0.0032, -0.001, dir.y) * 0.055;let pierW = mix(0.085, 0.125, smoothstep(deckY, -0.004, dir.y)) + haunch + footing;let deckHalfH = max(0.0034, pxCover * 2.2);' +
    'let isUpperDeck = (abs(dir.y - (deckY + deckHalfH * 0.45)) < deckHalfH * 0.55);let isLowerDeck = (abs(dir.y - (deckY - deckHalfH * 0.50)) < deckHalfH * 0.42);let isDeck = (isUpperDeck || isLowerDeck);' +
    'let isPier = (dir.y < deckY && abs(pierCell) < pierW);let chordThick = max(0.0016, pxCover * 1.15);let webThick = max(0.11, pxCover * 55.0);let diagA = abs(fract(wSpX * 76.0 + dir.y * 96.0) - 0.5);' +
    'let diagB = abs(fract(wSpX * 76.0 - dir.y * 96.0) - 0.5);let vertPost = abs(fract(wSpX * 76.0) - 0.5);let inTrussBand = (trussEnv > 0.04 && dir.y >= deckY && dir.y < trussTopY);' +
    'let isTruss = (inTrussBand && (abs(dir.y - trussTopY) < chordThick || min(min(diagA, diagB), vertPost * 1.15) < webThick));if (isDeck || isPier || isTruss) {' +
    'let pierShade = 0.62 + 0.48 * smoothstep(-pierW, pierW, pierCell) * max(sunDir.x, 0.25);let trussLit = 0.78 + 0.35 * smoothstep(deckY, trussTopY, dir.y) * (1.0 - badSky * 0.6);' +
    'var brCol = select(vec3<f32>(0.24, 0.31, 0.40) * trussLit, vec3<f32>(0.52, 0.58, 0.66) * pierShade, isPier || isUpperDeck);if (isLowerDeck && !isUpperDeck) {brCol = vec3<f32>(0.22, 0.27, 0.34) * pierShade;}' +
    'if (isPier && dir.y < 0.0032) {brCol = brCol * 0.38;}if (u.u_timeMode > 1.5) {let lampDot = smoothstep(0.24, 0.0, abs(fract(wSpX * 36.0) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH + 0.0018)), 0.0020);' +
    'let carHead = smoothstep(0.06, 0.0, abs(fract((wSpX - u.u_time * 0.032) * 7.5) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH * 0.5)), 0.0015);' +
    'let carTail = smoothstep(0.06, 0.0, abs(fract((wSpX + u.u_time * 0.028) * 6.5) - 0.5)) * step(abs(dir.y - (deckY + deckHalfH * 0.4)), 0.0015);' +
    'brCol = brCol * select(0.52, 0.14 * nightMoonMul, u.u_timeMode > 2.5) + vec3<f32>(1.0, 0.88, 0.62) * lampDot * 1.75 + vec3<f32>(1.0, 0.96, 0.88) * carHead * 1.65 + vec3<f32>(1.0, 0.18, 0.14) * carTail * 1.55;}' +
    'let atmBlueB = select(vec3<f32>(0.34, 0.54, 0.78), vec3<f32>(0.015, 0.028, 0.055) * nightMoonMul, u.u_timeMode > 2.5);' +
    'col = mix(brCol, mix(atmBlueB, horSky * 0.68, 0.35 + badSky * 0.45), clamp(0.08 + min(wSpX, 1.8) * 0.03 + badSky * 0.42 + u.u_weatherA.z * 0.62, 0.08, 0.96));}}}if (dir.y >= -0.002 && dir.y < 0.052 && wSpX < -0.14) {' +
    'let tipSlope = smoothstep(-0.34, -0.15, wSpX);let bwTop = 0.036 - tipSlope * 0.017;let deckTop = bwTop + 0.0042 * (1.0 - tipSlope * 0.65);let parapetTop = deckTop + 0.0048 * (1.0 - tipSlope);' +
    'let farTetraWave = (ridgedFbm(vec2<f32>(wSpX * 46.0, 1.7)) * 0.65 + noise(vec2<f32>(wSpX * 92.0, 3.3)) * 0.35);let farTetraTop = (bwTop * 0.86) * smoothstep(-0.30, -0.155, wSpX) * (0.62 + 0.52 * farTetraWave);' +
    'let inFarTetra = (wSpX > -0.29 && dir.y < farTetraTop);let polePhase = fract(wSpX * 6.5 + 0.22);let poleH = 0.022 * smoothstep(-0.16, -0.45, wSpX);' +
    'let inPole = (wSpX < -0.24 && dir.y >= parapetTop && dir.y < parapetTop + poleH && polePhase < 0.018);let wireSag = sin(clamp(polePhase / 0.98, 0.0, 1.0) * 3.14159265) * 0.0022;' +
    'let inWire = (wSpX < -0.24 && poleH > 0.006 && abs(dir.y - (parapetTop + poleH * 0.92 - wireSag)) < 0.00045);' +
    'let bollardMask = (dir.y >= parapetTop && dir.y < parapetTop + 0.0048 && fract(wSpX * 11.0 + 0.35) < 0.085 && wSpX < -0.20);if (dir.y < parapetTop || bollardMask || inFarTetra || inPole || inWire) {' +
    'let hRatioBw = clamp((dir.y + 0.002) / max(0.005, parapetTop + 0.002), 0.0, 1.0);let caissonJoint = smoothstep(0.026, 0.0, abs(fract(wSpX * 18.0) - 0.5)) * 0.34;let concTex = fbm(vec2<f32>(wSpX * 160.0, dir.y * 320.0));' +
    'let isDeckBand = step(bwTop, dir.y) * (1.0 - step(deckTop, dir.y));let isParapet = step(deckTop, dir.y);' +
    'var concCol = mix(vec3<f32>(0.40, 0.43, 0.47), vec3<f32>(0.72, 0.75, 0.78), smoothstep(0.20, 0.82, hRatioBw)) * (0.86 + 0.24 * concTex);' +
    'concCol = mix(concCol, vec3<f32>(0.88, 0.89, 0.88) * (0.92 + 0.14 * concTex), isDeckBand * 0.82);concCol = mix(concCol, concCol * 1.10, isParapet * (1.0 - tipSlope) * 0.65);concCol = concCol * (1.0 - caissonJoint);' +
    'if (inFarTetra) {let tShade = 0.58 + 0.42 * farTetraWave + 0.18 * smoothstep(0.0, farTetraTop, dir.y);concCol = vec3<f32>(0.52, 0.54, 0.56) * tShade * (0.88 + 0.22 * concTex);}let tideBand = smoothstep(0.24, 0.0, hRatioBw);' +
    'concCol = mix(concCol, vec3<f32>(0.07, 0.10, 0.09), tideBand * 0.86);' +
    'let surfSplashBw = smoothstep(0.14, 0.0, hRatioBw) * smoothstep(0.45, 0.85, noise(vec2<f32>(wSpX * 95.0 + u.u_time * 0.4, u.u_time * 1.6))) * smoothstep(0.18, 0.9, u.u_waveAmp);' +
    'concCol = mix(concCol, vec3<f32>(0.92, 0.96, 1.0), surfSplashBw * 0.74);if (bollardMask) {concCol = vec3<f32>(0.16, 0.18, 0.21);}' +
    'let bwLit = (0.68 + 0.32 * max(sunDir.y, 0.0) + 0.16 * max(sunDir.x, 0.0)) * select(1.0 - badSky * 0.34, 0.24 * nightMoonMul, u.u_timeMode > 2.5);' +
    'let aerialDist = clamp(0.14 + (-wSpX) * 0.16 + badSky * 0.38 + u.u_weatherA.z * 0.62, 0.12, 0.92);let aerialTint = select(vec3<f32>(0.44, 0.63, 0.84), vec3<f32>(0.015, 0.028, 0.055) * nightMoonMul, u.u_timeMode > 2.5);' +
    'col = mix(concCol * bwLit, mix(aerialTint, horSky * 0.72, 0.35 + badSky * 0.55), aerialDist);}}let lhX = -0.165;let lhCenter = vec2<f32>(lhX, 0.103);let beamPhase = u.u_time * 1.10;let sinAz = sin(beamPhase);' +
    'let cosAz = cos(beamPhase);let relBeam = vec2<f32>(wSpX, dir.y) - lhCenter;let beamDist = length(relBeam);let lhActive = clamp(select(0.0, 1.0, u.u_timeMode > 1.5) + badSky * 0.65, 0.0, 1.0);var inLhTower = false;' +
    'if (abs(wSpX - lhX) < 0.024 && dir.y >= 0.017 && dir.y < 0.119) {let lhH = (dir.y - 0.017) / 0.102;let dxLh = wSpX - lhX;var lhW = mix(0.0115, 0.0074, clamp((lhH - 0.13) / 0.61, 0.0, 1.0));if (lhH < 0.13) {lhW = 0.0148;}' +
    'else if (lhH >= 0.74 && lhH < 0.79) {lhW = 0.0122;}else if (lhH >= 0.79 && lhH < 0.90) {lhW = 0.0072;}else if (lhH >= 0.90) {lhW = 0.0080 * (1.0 - clamp((lhH - 0.90) / 0.10, 0.0, 0.92));}if (abs(dxLh) < lhW) {' +
    'let sx = clamp(dxLh / max(0.0005, lhW), -1.0, 1.0);let cylN = normalize(vec3<f32>(sx, 0.14, -sqrt(max(0.05, 1.0 - sx * sx))));let cylLit = 0.34 + 0.80 * max(dot(cylN, sunDir), 0.0) + 0.14 * (1.0 - abs(sx));' +
    'let seam = 1.0 - smoothstep(0.08, 0.0, abs(fract(lhH * 14.0) - 0.5)) * 0.12;let paintWear = (0.90 + 0.14 * noise(vec2<f32>(sx * 45.0, lhH * 130.0))) * seam;var lhCol = vec3<f32>(0.94, 0.95, 0.96) * paintWear;if (lhH < 0.13) {' +
    'lhCol = vec3<f32>(0.36, 0.39, 0.42) * paintWear;}else if (lhH > 0.36 && lhH < 0.58) {lhCol = vec3<f32>(0.84, 0.16, 0.15) * paintWear;}else if (lhH >= 0.74 && lhH < 0.79) {let railPost = step(0.76, fract(sx * 6.0));' +
    'let topRail = step(0.782, lhH);lhCol = mix(vec3<f32>(0.12, 0.14, 0.17), vec3<f32>(0.32, 0.36, 0.42), max(railPost, topRail) * 0.85);}else if (lhH >= 0.79 && lhH < 0.90) {let bar = step(0.82, fract(sx * 3.5 + 0.5));' +
    'let lensPos = sinAz * 0.55;let fresnelOptic = exp(-abs(sx - lensPos) * 14.0) * (0.5 + 0.5 * max(0.0, -cosAz));' +
    'let dayGlass = mix(vec3<f32>(0.42, 0.66, 0.80) * cylLit, vec3<f32>(1.0, 0.97, 0.85), clamp(pow(max(0.0, 1.0 - abs(sx)), 4.0) * 0.5 + fresnelOptic * 0.75, 0.0, 1.0));' +
    'let nightGlass = vec3<f32>(1.0, 0.94, 0.64) * (1.35 + 2.4 * fresnelOptic + 1.4 * pow(max(0.0, -cosAz), 10.0));lhCol = mix(mix(dayGlass, nightGlass, lhActive), vec3<f32>(0.12, 0.15, 0.18), bar * 0.90);}else if (lhH >= 0.90) {' +
    'lhCol = vec3<f32>(0.76, 0.15, 0.14);}if (u.u_timeMode > 2.5 && (lhH < 0.79 || lhH >= 0.90)) {lhCol = lhCol * 0.24 * nightMoonMul;}let litLh = select(lhCol * cylLit, lhCol, lhH >= 0.79 && lhH < 0.90 && lhActive > 0.2);' +
    'col = mix(litLh, horSky * 0.94, 0.22 + u.u_weatherA.z * 0.48);inLhTower = true;}}if (lhActive > 0.05 && !inLhTower) {let lhDir3 = normalize(vec3<f32>(lhX * 0.3825, 0.103, 1.0));' +
    'let lhPos3 = vec3<f32>(0.0, 4.08, 1.82) + lhDir3 * 360.0;let bDir1 = normalize(vec3<f32>(cosAz, -0.026, sinAz));let bDir2 = normalize(vec3<f32>(-cosAz, -0.026, -sinAz));let w0Lh = ori - lhPos3;let b1 = dot(dir, bDir1);' +
    'let d1 = dot(dir, w0Lh);let e1 = dot(bDir1, w0Lh);let den1 = max(1e-4, 1.0 - b1 * b1);let t1Cl = (b1 * e1 - d1) / den1;let s1Cl = (e1 - b1 * d1) / den1;var volBeam = 0.0;if (t1Cl > 0.0 && s1Cl > 0.5) {' +
    'let perp1 = length((ori + dir * t1Cl) - (lhPos3 + bDir1 * s1Cl));let rCore1 = 0.55 + s1Cl * 0.024;let rSheath1 = 1.35 + s1Cl * 0.058;let core1 = exp(-((perp1 / rCore1) * (perp1 / rCore1)) * 2.1) * 0.78;' +
    'let sheath1 = exp(-((perp1 / rSheath1) * (perp1 / rSheath1)) * 1.5) * 0.34;let att1 = exp(-s1Cl * 0.0085) * smoothstep(0.5, 9.0, s1Cl) / (1.0 + s1Cl * 0.004);volBeam = volBeam + (core1 + sheath1) * att1;}let b2 = dot(dir, bDir2);' +
    'let d2 = dot(dir, w0Lh);let e2 = dot(bDir2, w0Lh);let den2 = max(1e-4, 1.0 - b2 * b2);let t2Cl = (b2 * e2 - d2) / den2;let s2Cl = (e2 - b2 * d2) / den2;if (t2Cl > 0.0 && s2Cl > 0.5) {' +
    'let perp2 = length((ori + dir * t2Cl) - (lhPos3 + bDir2 * s2Cl));let rCore2 = 0.55 + s2Cl * 0.024;let rSheath2 = 1.35 + s2Cl * 0.058;let core2 = exp(-((perp2 / rCore2) * (perp2 / rCore2)) * 2.1) * 0.78;' +
    'let sheath2 = exp(-((perp2 / rSheath2) * (perp2 / rSheath2)) * 1.5) * 0.34;let att2 = exp(-s2Cl * 0.0085) * smoothstep(0.5, 9.0, s2Cl) / (1.0 + s2Cl * 0.004);volBeam = volBeam + (core2 + sheath2) * att2;}' +
    'let faceCam = max(pow(max(0.0, dot(vec2<f32>(cosAz, sinAz), -normalize(lhDir3.xz))), 24.0), pow(max(0.0, dot(vec2<f32>(-cosAz, -sinAz), -normalize(lhDir3.xz))), 24.0));' +
    'let starH = exp(-abs(relBeam.x) * 52.0) * exp(-abs(relBeam.y) * 360.0);let starV = exp(-abs(relBeam.y) * 60.0) * exp(-abs(relBeam.x) * 360.0);' +
    'let lensFlash = exp(-beamDist * 125.0) * (0.14 + 2.3 * faceCam) + (starH + starV) * faceCam * 0.95;let beamCol = vec3<f32>(1.0, 0.94, 0.72) * (1.35 + u.u_weatherA.z * 0.85);' +
    'col = col + beamCol * (volBeam * 0.68 + lensFlash) * lhActive * 0.56;}var pier: PierHit;if (textureDimensions(u_pierT).x > 1u) {let pix = vec2<i32>(in.pos.xy);let pT = textureLoad(u_pierT, pix, 0).r;' +
    'let pN = textureLoad(u_pierN, pix, 0);let pL = textureLoad(u_pierL, pix, 0);pier.hit = pT > 0.0;pier.t = select(1.20, pT, pT > 0.0);pier.n = pN.xyz;pier.mat = pN.w;pier.ao = pL.r;pier.shd = pL.g;}else {' +
    'pier = resolvePier(ori, dir, uv.y, sunDir);}let preHitBw = pier.hit;let preTBw = pier.t;let preBwMat = pier.mat;let preBwHighOpaque = preHitBw && (ori.y + dir.y * preTBw) > max(0.85, u.u_waveAmp * 1.45 + 0.65);' +
    'var n = vec3<f32>(0.0, 1.0, 0.0);var waveH = -0.18;var fresnel = 0.0;var refl = horSky;let baseDeepWater = select(vec3<f32>(0.002, 0.018, 0.052), vec3<f32>(0.0005, 0.004, 0.016) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let baseSssCol = select(vec3<f32>(0.008, 0.135, 0.195), vec3<f32>(0.003, 0.032, 0.075) * nightMoonMul, u.u_timeMode > 2.5);var deepWater = baseDeepWater;var sssCol = baseSssCol;if (dir.y < 0.045 && !preBwHighOpaque) {' +
    'var p = vec3<f32>(0.0);let dist = raymarchSea(ori, dir, u.u_time, u.u_waveAmp, &p);waveH = p.y;let relP = p - ori;let stormN = clamp((u.u_waveAmp - 1.6) / 2.4, 0.0, 1.0);' +
    'let eps = max(mix(0.016, 0.042, stormN), dot(relP, relP) * mix(0.00008, 0.00018, stormN));n = getSeaNormal(p, eps, u.u_time, u.u_waveAmp);let rawWindSea = abs(u.u_weatherB.y);let windNormSea = clamp(rawWindSea / 20.0, 0.0, 1.0);' +
    'let effAmpSea = max(u.u_waveAmp, pow(max(0.0, windNormSea), 1.65) * 1.45);let seaGust = fbm(vec2<f32>(p.x * 0.016 - u.u_time * rawWindSea * 0.055, p.z * 0.026 + u.u_time * 0.09));' +
    'let gustPatch = smoothstep(0.32, 0.78, seaGust) * windNormSea;let midDetail = exp(-dist * 0.0085);let farDetail = exp(-dist * 0.0022);let windGain = (0.045 + pow(max(0.0, windNormSea), 0.85) * 1.15) * (0.78 + gustPatch * 0.55);' +
    'let bwZone = smoothstep(14.0, 4.4, p.z);let clapotisPhase = sin(u.u_time * 1.35) * cos(max(0.0, p.z - 4.4) * 0.85) * 0.25 * bwZone;let wDrift1 = vec2<f32>(-u.u_time * rawWindSea * 0.038, u.u_time * (0.11 + rawWindSea * 0.015));' +
    'let ripUv1 = p.xz * vec2<f32>(1.35, 1.85) + wDrift1 + vec2<f32>(0.0, clapotisPhase);let ripUv2 = OCT_ROT * p.xz * vec2<f32>(2.9, 3.8) - wDrift1 * 0.85 + vec2<f32>(0.0, -clapotisPhase * 0.8);' +
    'let texN1 = textureSampleLevel(u_noiseTex, u_noiseSamp, ripUv1 * 0.024, 0.0).rgb - 0.5;let texN2 = textureSampleLevel(u_noiseTex, u_noiseSamp, ripUv2 * 0.036, 0.0).rgb - 0.5;' +
    'let farRipUv = p.xz * vec2<f32>(0.45, 1.15) + vec2<f32>(u.u_time * 0.11, -u.u_time * 0.09);let texNFar = textureSampleLevel(u_noiseTex, u_noiseSamp, farRipUv * 0.020, 0.0).rgb - 0.5;let farSlope = texNFar.rg * 0.060 * farDetail;' +
    'var nearRipSlope = vec2<f32>(0.0);if (dist < 48.0) {let texN3 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p.xz * 7.8 + vec2<f32>(u.u_time * 0.48, -u.u_time * 0.34)) * 0.048, 0.0).rgb - 0.5;' +
    'let texN4 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * p.xz * 15.5 - vec2<f32>(u.u_time * 0.38, u.u_time * 0.28)) * 0.056, 0.0).rgb - 0.5;nearRipSlope = (texN3.rb * 0.046 + texN4.rg * 0.030) * exp(-dist * 0.045);}' +
    'var diffractSlope = vec2<f32>(0.0);if (p.z < 11.5) {let dTex1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p.xz * vec2<f32>(8.5, 11.0) + texN1.rg * 2.2 + vec2<f32>(u.u_time * 0.45, u.u_time * 0.72)) * 0.056, 0.0).rgb - 0.5;' +
    'let dTex2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * p.xz * 17.0 - vec2<f32>(u.u_time * 0.62, u.u_time * 0.58)) * 0.070, 0.0).rgb - 0.5;' +
    'diffractSlope = (dTex1.rg * 0.085 + dTex2.rb * 0.055) * smoothstep(11.5, 4.2, p.z);}let slickField = fbm(vec2<f32>(p.x * 0.012 + fbm(p.xz * 0.025) * 1.8, p.z * 0.032 - u.u_time * 0.015));' +
    'let currentSlick = 1.0 - smoothstep(0.46, 0.54, abs(slickField - 0.50)) * 0.62 * (1.0 - smoothstep(0.5, 1.6, u.u_waveAmp));var rainRipSlope = vec2<f32>(0.0);if (u.u_weatherA.y > 0.05 && dist < 34.0) {let rDropUv = p.xz * 6.5;' +
    'let rCell = floor(rDropUv);let rF = fract(rDropUv) - 0.5;let rSeed = hash21(rCell);let rPhase = fract(u.u_time * 2.4 + rSeed * 19.7);let rDist = length(rF - (vec2<f32>(hash21(rCell + 3.1), hash21(rCell + 7.4)) - 0.5) * 0.45);' +
    'let ring = sin((rDist - rPhase * 0.44) * 58.0) * exp(-abs(rDist - rPhase * 0.44) * 26.0) * (1.0 - rPhase) * step(0.45, rSeed);' +
    'rainRipSlope = normalize(rF + vec2<f32>(1e-4)) * ring * clamp(u.u_weatherA.y, 0.0, 1.8) * 0.14 * exp(-dist * 0.06);}let calmRipScale = mix(0.58, 1.12, smoothstep(0.08, 0.65, u.u_waveAmp)) * windGain * currentSlick;' +
    'let fineSlope = ((texN1.rg * 0.165 + texN2.gb * 0.115) * midDetail + farSlope + nearRipSlope) * calmRipScale + diffractSlope + rainRipSlope;n = normalize(n + vec3<f32>(fineSlope.x, 0.0, fineSlope.y));' +
    'let cosTheta = clamp(max(dot(n, -dir), 0.0), 0.0, 1.0);fresnel = clamp((0.02 + 0.98 * pow(max(0.0, 1.0 - cosTheta), 4.6)), 0.0, 0.96);let reflDir = reflect(dir, n);' +
    'refl = getUnifiedSky(reflDir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, LITE0);if (p.z < 11.5) {let tetraShadowRefl = smoothstep(11.5, 4.8, p.z) * (0.42 + 0.30 * sin(p.x * 2.6 + n.x * 6.0));' +
    'let darkTetraRefl = select(vec3<f32>(0.08, 0.13, 0.19), vec3<f32>(0.01, 0.02, 0.04), u.u_timeMode > 2.5);refl = mix(refl, darkTetraRefl, clamp(tetraShadowRefl * 0.55, 0.0, 0.62));}let distOutZ = max(0.0, p.z - 4.4);' +
    'let bedDepthC = 0.95 + pow(max(0.0, distOutZ), 1.28) * 0.55;let litBedC = select(1.0, 0.25, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);let refrRayC = refract(dir, n, 0.75);' +
    'let bedUvC = (p.xz + refrRayC.xz * (0.28 + bedDepthC * 0.24)) * 0.78;let kelpSwayC = sin(u.u_time * 1.55 + p.x * 0.85 + p.z * 0.55) * 0.20;let kelpMaskC = smoothstep(0.32, 0.78, fbm(bedUvC * 2.6 + vec2<f32>(kelpSwayC, 0.0)));' +
    'var subTetraHit = 0.0;var subTetraDepth = bedDepthC;var subTetraN = vec3<f32>(0.0, 1.0, 0.0);var subTetraPos = p;if (p.z < 9.6) {var tSub = 0.04;var mSub = 0.0;for (var si: i32 = 0;si < select(32, 12, LITE0);si = si + 1) {' +
    'let spSub = p + refrRayC * tSub;let dSub = mapBreakwaterScene(spSub, &mSub);if (dSub < 0.008) {subTetraHit = 1.0;subTetraDepth = tSub;subTetraPos = spSub;subTetraN = calcBreakwaterNormal(spSub, mSub);break;}' +
    'tSub = tSub + max(select(0.025, 0.06, LITE0), dSub * 0.85);if (tSub > 3.6 || spSub.z > 9.6) {break;}}}var seaCaustC = 0.0;if (dist < 90.0) {' +
    'let cUvR = select(bedUvC * 4.2, subTetraPos.xz * 3.8 + subTetraPos.y * 1.5, subTetraHit > 0.5) + vec2<f32>(u.u_time * 0.38, -u.u_time * 0.31);' +
    'seaCaustC = pow(max(0.0, clamp((1.0 - abs(noise(cUvR) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUvR * 1.35) * 2.0 - 1.0)), 0.0, 1.0)), 2.6);}' +
    'var seaFloorCol = mix(vec3<f32>(0.20, 0.22, 0.14), vec3<f32>(0.07, 0.11, 0.05), kelpMaskC * 0.90);if (subTetraHit > 0.5) {let subAlgae = fbm(subTetraPos.xz * 4.5 + subTetraPos.y * 3.2);' +
    'let subConc = mix(vec3<f32>(0.32, 0.29, 0.20), vec3<f32>(0.12, 0.13, 0.06), smoothstep(0.3, 0.75, subAlgae));let subLit = max(0.22, dot(subTetraN, sunDir) * 0.75 + 0.35);' +
    'seaFloorCol = subConc * subLit + vec3<f32>(0.55, 0.58, 0.44) * seaCaustC * subLit * 1.35;}seaFloorCol = seaFloorCol * litBedC;let effDepthC = select(bedDepthC, subTetraDepth, subTetraHit > 0.5);' +
    'let polBoostC = mix(1.0, 0.32, clamp(u.u_polarized, 0.0, 1.0));let bedVisC = clamp(exp(-effDepthC * 0.42 * polBoostC), 0.0, 0.96);deepWater = mix(deepWater, seaFloorCol * exp(-vec3<f32>(0.45, 0.15, 0.10) * effDepthC), bedVisC);' +
    'let polCut = clamp(u.u_polarized, 0.0, 1.0);let crestHeight = clamp((waveH + 0.18) / max(0.15, u.u_waveAmp), -1.0, 1.2);let selfShadow = clamp(0.14 + 0.86 * smoothstep(-0.88, 0.54, crestHeight), 0.10, 1.0);' +
    'let slopeSun = clamp(0.46 + 0.54 * dot(n, sunDir), 0.22, 1.12);let mieFwd = pow(max(0.0, dot(dir, sunDir) * 0.5 + 0.5), 2.4) * (1.0 - badSky * 0.72);' +
    'let thinCrest = smoothstep(0.08, 0.86, crestHeight) * (0.45 + 0.55 * max(0.0, -n.z));let waveSss = sssCol * (0.035 + 0.58 * thinCrest * (0.45 + 0.95 * mieFwd));' +
    'let tetraSkyAo = 1.0 - smoothstep(12.2, 4.2, p.z) * (0.52 + 0.28 * ridgedFbm(p.xz * 0.65));let skyReflWeight = clamp((fresnel * mix(0.76, 0.18, polCut) + 0.025) * tetraSkyAo, 0.0, 0.92);' +
    'var sea = mix(deepWater * selfShadow * slopeSun + waveSss, refl * tetraSkyAo, skyReflWeight);let distRough = clamp(0.024 + (1.0 - exp(-dist * 0.0038)) * 0.16 + (1.0 - currentSlick) * 0.035, 0.020, 0.24);' +
    'let halfSun = normalize(sunDir - dir);let nStretch = normalize(vec3<f32>(n.x * 1.30, n.y, n.z * 0.46));let pathAlign = max(dot(nStretch, halfSun), 0.0);' +
    'let gA = noise(OCT_ROT * p.xz * 9.5 + vec2<f32>(u.u_time * 1.05, -u.u_time * 0.85));let gB = noise(OCT_ROT * OCT_ROT * p.xz * 15.5 + vec2<f32>(-u.u_time * 0.90, u.u_time * 1.15));' +
    'let facetPop = smoothstep(0.68, 0.96, gA * gB * 1.75) * exp(-dist * 0.0045) * smoothstep(0.02, 0.30, windNormSea);' +
    'let diamondSpark = pow(max(0.0, facetPop), 2.4) * pow(max(0.0, pathAlign), 65.0) * 2.1 + pow(max(0.0, facetPop), 3.2) * pow(max(0.0, pathAlign), 18.0) * 0.48;' +
    'let oceanBrdf = ggxSeaSpec(n, -dir, sunDir, distRough, 0.022) * 0.72 + pow(max(dot(n, halfSun), 0.0), 460.0) * (1.1 + facetPop * 2.8) + diamondSpark;' +
    'sea = sea + sunCol * oceanBrdf * (1.0 - badSky * 0.94) * (1.0 - clamp(u.u_weatherA.z, 0.0, 1.0) * 0.95) * mix(0.78, 0.32, polCut) * tetraSkyAo;let lhSeaX = lhX + sinAz * 0.18;' +
    'let lhSeaGlow = exp(-abs(wSpX - lhSeaX + n.x * 0.05) * 18.0) * exp(-abs(dir.y) * 20.0) * (0.25 + 0.75 * max(0.0, -cosAz)) * lhActive;sea = sea + vec3<f32>(1.0, 0.91, 0.60) * lhSeaGlow * (0.32 + 0.68 * fresnel);' +
    'if (hlPower > 0.01 && dist < 48.0) {let toSeaHl = p - hlOri;let dSeaHl = length(toSeaHl);let lSeaHl = -toSeaHl / max(dSeaHl, 0.001);let cosSeaHl = dot(-lSeaHl, hlAim);' +
    'let coneSeaHl = smoothstep(0.972, 0.996, cosSeaHl) * 1.85 + smoothstep(0.89, 0.975, cosSeaHl) * 0.24;let attSeaHl = 1.0 / (1.0 + 0.036 * dSeaHl * dSeaHl);let specSeaHl = ggxSeaSpec(n, -dir, lSeaHl, distRough, 0.028) * 2.4;' +
    'let diffSeaHl = (sssCol * 0.55 + vec3<f32>(0.04, 0.14, 0.18)) * max(dot(n, lSeaHl), 0.15);sea = sea + hlCol * (diffSeaHl + vec3<f32>(specSeaHl)) * coneSeaHl * attSeaHl;}if (dir.y > -0.045 && wSpX > -0.15 && wSpX < 4.50) {' +
    'let twRefl = smoothstep(0.046, 0.006, abs(wSpX - 0.015 + n.x * 0.025)) * exp(-abs(dir.y) * 28.0);' +
    'let pierRefl = smoothstep(0.18, 0.05, abs(fract((wSpX - 0.06 + n.x * 0.02) * 11.5) - 0.5)) * step(0.06, wSpX) * exp(-abs(dir.y) * 85.0);let structShadow = clamp(twRefl * 0.50 + pierRefl * 0.55, 0.0, 0.68) * (0.4 + 0.6 * fresnel);' +
    'sea = mix(sea, deepWater * 0.65, structShadow);}if (u.u_timeMode > 1.5 && wSpX > 0.06 && wSpX < 4.50 && dir.y > -0.032) {' +
    'let brReflStreak = smoothstep(0.26, 0.0, abs(fract((wSpX + n.x * 0.04) * 36.0) - 0.5)) * exp(-abs(dir.y) * 48.0);sea = sea + vec3<f32>(1.0, 0.86, 0.56) * brReflStreak * 0.46 * (0.4 + 0.6 * fresnel);}' +
    'let chopGate = smoothstep(0.16, 0.85, effAmpSea * (0.65 + windNormSea * 0.85));let crestBand = smoothstep(effAmpSea * 0.34 - 0.16, effAmpSea * 0.86 - 0.14, waveH);let warpUv = p.xz + texN1.rg * 1.85 + texN2.gb * 0.95;' +
    'var foamTex = 0.45;var laceCell = 0.35;var microBubble = 0.5;var plumeZone = 0.0;var sarashi = 0.0;var spindrift = 0.0;' +
    'let swashPulse = 0.56 + 0.44 * (sin(u.u_time * 1.32 + p.x * 0.34) * 0.65 + cos(u.u_time * 0.88 - p.x * 0.21) * 0.35);if (dist < select(240.0, 40.0, LITE0)) {' +
    'foamTex = ridgedFbm(vec2<f32>(warpUv.x * 1.65 - u.u_time * rawWindSea * 0.08, warpUv.y * 2.05 + u.u_time * (1.15 + windNormSea * 0.75)));' +
    'let laceWeb1 = 1.0 - smoothstep(0.14, 0.56, ridgedFbm(warpUv * 4.6 - vec2<f32>(u.u_time * rawWindSea * 0.04, u.u_time * 0.62)));' +
    'let laceWeb2 = 1.0 - smoothstep(0.18, 0.64, ridgedFbm(OCT_ROT * warpUv * 9.8 + vec2<f32>(u.u_time * 0.42, -u.u_time * 0.55)));laceCell = laceWeb1 * 0.64 + laceWeb2 * 0.36;' +
    'microBubble = smoothstep(0.30, 0.88, noise(p.xz * 26.0 + texN1.rb * 8.0) * 0.6 + noise(p.xz * 62.0) * 0.4);let tetraSurfZone = smoothstep(13.8, 3.6, p.z) * smoothstep(0.05, 0.34, effAmpSea);' +
    'let trailZone = smoothstep(18.5, 5.2, p.z) * smoothstep(0.10, 0.45, effAmpSea);' +
    'let trailLace = (1.0 - smoothstep(0.10, 0.48, ridgedFbm(warpUv * 6.8 + vec2<f32>(u.u_time * 0.18, -u.u_time * 0.28)))) * smoothstep(0.35, 0.80, fbm(p.xz * 0.45 - vec2<f32>(0.0, u.u_time * 0.12)));' +
    'plumeZone = smoothstep(15.2, 4.2, p.z) * smoothstep(0.06, 0.40, effAmpSea) * smoothstep(0.18, 0.68, foamTex * 0.7 + laceWeb1 * 0.3) * swashPulse;' +
    'sarashi = max(tetraSurfZone * smoothstep(0.24, 0.74, foamTex * 0.50 + laceCell * 0.50) * swashPulse, trailZone * trailLace * 0.58);' +
    'let spindriftGate = smoothstep(0.42, 0.95, windNormSea) * smoothstep(effAmpSea * 0.22 - 0.16, effAmpSea * 0.78 - 0.14, waveH);' +
    'let spindriftStreak = ridgedFbm(vec2<f32>(p.x * 0.65 - u.u_time * rawWindSea * 0.45, p.z * 4.8 + texN1.g * 2.0));spindrift = spindriftGate * smoothstep(0.46, 0.86, spindriftStreak) * (0.6 + 0.6 * gustPatch) * 0.72;}' +
    'else if (crestBand > 0.01) {foamTex = noise(warpUv * 1.45);}let whitecap = crestBand * smoothstep(-0.12, 0.68, -n.z + windNormSea * 0.25) * (0.72 + 0.48 * foamTex) * chopGate * (0.75 + gustPatch * 0.55);' +
    'let foamMask = clamp(max(max(whitecap, sarashi * 0.95), spindrift), 0.0, 0.97);var gapVortex = 0.0;var subBubbleCloud = 0.0;if (p.z < 13.5) {var mGap = 0.0;g_shade = true;' +
    'let dGap = mapBreakwaterScene(vec3<f32>(p.x, p.y, p.z), &mGap);g_shade = false;let narrowChannel = smoothstep(1.35, 0.04, dGap) * smoothstep(-0.02, 0.08, dGap);' +
    'let outSurge = 0.5 + 0.5 * sin(u.u_time * 1.45 - p.z * 0.65 + p.x * 0.32);let eddyWarp = vec2<f32>(sin(p.z * 2.4 + u.u_time * 1.8) * 0.35, cos(p.x * 2.6 - u.u_time * 1.5) * 0.35);' +
    'let streakFlow = ridgedFbm(vec2<f32>((p.x + eddyWarp.x) * 3.8, (p.z + eddyWarp.y) * 1.6 + u.u_time * 1.85));gapVortex = narrowChannel * smoothstep(0.32, 0.84, streakFlow) * outSurge * smoothstep(0.08, 0.42, effAmpSea);' +
    'subBubbleCloud = smoothstep(11.8, 4.4, p.z) * smoothstep(0.25, 0.78, fbm(warpUv * 3.2 - vec2<f32>(0.0, u.u_time * 0.45))) * swashPulse * smoothstep(0.10, 0.55, effAmpSea);}' +
    'let totalFoam = clamp(max(foamMask, gapVortex * 0.92), 0.0, 0.98);var foamN = n;if (totalFoam > 0.002) {let foamBumpX = (noise((p.xz + vec2<f32>(0.03, 0.0)) * 28.0) - microBubble) * 0.65;' +
    'let foamBumpZ = (noise((p.xz + vec2<f32>(0.0, 0.03)) * 28.0) - microBubble) * 0.65;foamN = normalize(vec3<f32>(n.x * 0.45 + foamBumpX * totalFoam, 1.0, n.z * 0.45 + foamBumpZ * totalFoam));}' +
    'let foamShade = 0.78 + 0.24 * max(dot(foamN, sunDir), 0.0) * (1.0 - badSky * 0.6);let foamBase = select(vec3<f32>(0.96, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let foamCol = foamBase * foamShade * (0.82 + 0.24 * microBubble);let aeratedPlumeCol = mix(sssCol * 0.92, foamCol * 0.74, 0.56);sea = mix(sea, aeratedPlumeCol, clamp(max(plumeZone * 0.54, subBubbleCloud * 0.62), 0.0, 0.66));' +
    'sea = mix(sea, mix(aeratedPlumeCol, foamCol, smoothstep(0.18, 0.66, totalFoam)), totalFoam);let shipX = -130.0 + fract(u.u_time * 0.0040) * 520.0;let shipZ = 310.0;let wakeDx = p.x - shipX;let wakeDz = abs(p.z - shipZ);' +
    'if (wakeDx < 0.0 && wakeDx > -78.0) {let wakeHalfW = 1.4 + (-wakeDx) * 0.15;let wakeEnv = smoothstep(wakeHalfW, wakeHalfW * 0.18, wakeDz) * smoothstep(-78.0, -4.0, wakeDx);' +
    'let wakeFoam = wakeEnv * smoothstep(0.32, 0.78, fbm(p.xz * 1.4 + vec2<f32>(u.u_time * 0.5, 0.0)));sea = mix(sea, foamCol * 0.92, wakeFoam * 0.62);}' +
    'let rainMistSea = clamp(u.u_weatherA.y * 0.48, 0.0, 0.85) * (1.0 - exp(-dist * 0.012)) * (0.72 + 0.28 * fbm(p.xz * 0.06 - vec2<f32>(u.u_time * 0.3, 0.0)));' +
    'sea = mix(sea, mix(horSky * 0.78, vec3<f32>(0.55, 0.64, 0.72), 0.45), rainMistSea * 0.48);if (dist < 1549.5) {if (abs(seaCond0 - 2.0) < 0.2) {' +
    'sea = mix(sea, vec3<f32>(0.16, 0.22, 0.11) * select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5), 0.58 * exp(-dist * 0.006));}else if (abs(seaCond0 - 3.0) < 0.2) {' +
    'let rtBand = smoothstep(0.38, 0.82, fbm(p.xz * 0.08 + vec2<f32>(u.u_time * 0.04, 0.0)));sea = mix(sea, vec3<f32>(0.36, 0.10, 0.06) * select(1.0, 0.15, u.u_timeMode > 2.5), rtBand * 0.62 * exp(-dist * 0.005));' +
    'if (u.u_timeMode > 1.5) {sea = sea + vec3<f32>(0.08, 0.52, 1.0) * clamp(foamMask * 1.4 + rtBand * 0.28, 0.0, 1.0) * 1.45 * exp(-dist * 0.015);}}else if (abs(seaCond0 - 4.0) < 0.2) {' +
    'let kearashi = smoothstep(0.28, 0.82, fbm(p.xz * 0.18 - vec2<f32>(u.u_time * 0.22, u.u_time * 0.14))) * exp(-dist * 0.012);sea = mix(sea, horSky * 0.92 + vec3<f32>(0.18), kearashi * 0.56);}' +
    'let fogAmtSea0 = clamp(pureFog0 + u.u_weatherA.y * 0.16, 0.0, 1.0);let seaFogDensity = 0.00055 + pow(max(0.0, fogAmtSea0), 1.35) * 0.034;' +
    'let horizonBlend = clamp(exp(-dist * seaFogDensity) * smoothstep(1550.0, 960.0, dist), 0.0, 1.0);let seaFogCol = select(vec3<f32>(0.68, 0.73, 0.78), vec3<f32>(0.032, 0.044, 0.064), u.u_timeMode > 2.5);' +
    'let marineHazeCol = mix(mix(col, horSky * 0.84 + sssCol * 0.15, 0.22 * (1.0 - badSky)), seaFogCol, clamp(fogAmtSea0 * 1.15, 0.0, 1.0));col = mix(marineHazeCol, sea, horizonBlend);}}' +
    'if (u.u_weatherB.z > 0.25 && abs(dir.y) < 0.028) {let mirW = sin(wSpX * 42.0 + u.u_time * 5.2) * cos(dir.y * 280.0 - u.u_time * 3.8);' +
    'col = mix(col, horSky * 1.05, clamp((0.028 - abs(dir.y)) * 18.0 * (0.5 + 0.5 * mirW) * u.u_weatherB.z, 0.0, 0.48));}let shipScreenX = ((-130.0 + fract(u.u_time * 0.0040) * 520.0) / 310.0) * 2.6143791;let sDx = wSpX - shipScreenX;' +
    'if (abs(sDx) < 0.032 && dir.y >= -0.0012 && dir.y < 0.0135) {let bowRake = max(0.0, dir.y) * 1.35;let hullTop = mix(0.0034, 0.0048, smoothstep(0.010, 0.025, sDx));' +
    'let inHull = (sDx > -0.024 && sDx < (0.023 + bowRake) && dir.y < hullTop);let inWaterline = (inHull && dir.y < 0.0011);let inBridge = (sDx > -0.018 && sDx < -0.006 && dir.y >= hullTop && dir.y < 0.0092);' +
    'let inStack = (sDx > -0.0145 && sDx < -0.0105 && dir.y >= 0.0088 && dir.y < 0.0114);let inMastF = (abs(sDx - 0.016) < 0.00055 && dir.y >= hullTop && dir.y < 0.0118);' +
    'let inMastA = (abs(sDx + 0.012) < 0.00060 && dir.y >= 0.0092 && dir.y < 0.0132);if (inHull || inBridge || inStack || inMastF || inMastA) {var vCol = select(vec3<f32>(0.13, 0.17, 0.23), vec3<f32>(0.88, 0.91, 0.94), inBridge);' +
    'if (inWaterline) {vCol = vec3<f32>(0.48, 0.14, 0.12);}if (inStack) {vCol = select(vec3<f32>(0.78, 0.20, 0.15), vec3<f32>(0.94, 0.95, 0.96), abs(dir.y - 0.0101) < 0.00035);}if (inMastF || inMastA) {' +
    'vCol = vec3<f32>(0.32, 0.36, 0.42);}if (u.u_timeMode > 1.5) {vCol = vCol * select(0.48, 0.14 * nightMoonMul, u.u_timeMode > 2.5);if (inBridge && fract(dir.y * 900.0) > 0.55 && fract(sDx * 700.0) > 0.45) {' +
    'vCol = vec3<f32>(1.0, 0.88, 0.58) * 1.45;}if (inMastF && dir.y > 0.0108) {vCol = vec3<f32>(0.25, 1.0, 0.45) * 1.85;}if (inMastA && dir.y > 0.0122) {vCol = vec3<f32>(1.0, 0.94, 0.72) * 1.95;}}' +
    'col = mix(vCol, horSky * 0.96, clamp(0.42 + badSky * 0.35 + u.u_weatherA.z * 0.45, 0.38, 0.96));}}if (preHitBw) {let tBw = preTBw;solidHitDist = tBw;let matId = preBwMat;let hp = ori + dir * tBw;let geomN = pier.n;var bn = geomN;' +
    'let distFadeBw = exp(-tBw * 0.050);let uvTriXZ = hp.xz;let uvTriXY = vec2<f32>(hp.x * 0.85 + hp.z * 0.35, hp.y);let uvTriZY = vec2<f32>(hp.z * 0.85 - hp.x * 0.35, hp.y);let wTri = abs(geomN);' +
    'let triW = wTri / max(1e-4, wTri.x + wTri.y + wTri.z);var concMacro = 0.5;var concToneOrg = 0.5;var warmShiftOrg = 0.5;var erodePatch = 0.0;var coarseGravel = 0.0;var fineSand = 0.0;var microGrit = 0.0;if (LITE0) {' +
    'let domUv = select(select(uvTriZY, uvTriXY, wTri.z >= wTri.x), uvTriXZ, wTri.y >= max(wTri.x, wTri.z));concMacro = fbm(domUv * 1.45);concToneOrg = fbm(domUv * 0.52 + vec2<f32>(4.2, 1.7));' +
    'warmShiftOrg = fbm(domUv * 0.85 - vec2<f32>(2.6, 5.3));erodePatch = smoothstep(0.36, 0.76, concMacro * 0.65 + fbm(domUv * 4.2) * 0.35);' +
    'let gritPack = textureSampleLevel(u_noiseTex, u_noiseSamp, (domUv * 72.0 + 0.5) * 0.0009765625, 0.0).rgb - vec3<f32>(0.5);coarseGravel = gritPack.r;fineSand = noise(domUv * 210.0) - 0.5;microGrit = gritPack.b * distFadeBw;}else {' +
    'concMacro = fbm(uvTriXZ * 1.45) * triW.y + fbm(uvTriXY * 1.45 + vec2<f32>(3.1, 7.4)) * triW.z + fbm(uvTriZY * 1.45 + vec2<f32>(8.3, 1.9)) * triW.x;' +
    'concToneOrg = fbm(uvTriXZ * 0.52 + vec2<f32>(4.2, 1.7)) * triW.y + fbm(uvTriXY * 0.52 + vec2<f32>(7.1, 2.3)) * triW.z + fbm(uvTriZY * 0.52 + vec2<f32>(1.9, 6.4)) * triW.x;' +
    'warmShiftOrg = fbm(uvTriXZ * 0.85 - vec2<f32>(2.6, 5.3)) * triW.y + fbm(uvTriXY * 0.85 + vec2<f32>(5.4, 3.8)) * triW.z + fbm(uvTriZY * 0.85 - vec2<f32>(6.1, 1.2)) * triW.x;' +
    'erodePatch = smoothstep(0.36, 0.76, concMacro * 0.65 + (fbm(uvTriXZ * 4.2) * triW.y + fbm(uvTriXY * 4.2) * triW.z + fbm(uvTriZY * 4.2) * triW.x) * 0.35);' +
    'coarseGravel = (noise(uvTriXZ * 72.0) * triW.y + noise(uvTriXY * 72.0) * triW.z + noise(uvTriZY * 72.0) * triW.x) - 0.5;' +
    'fineSand = (noise(uvTriXZ * 210.0) * triW.y + noise(uvTriXY * 210.0) * triW.z + noise(uvTriZY * 210.0) * triW.x) - 0.5;' +
    'microGrit = ((noise(uvTriXZ * 480.0) * triW.y + noise(uvTriXY * 480.0) * triW.z + noise(uvTriZY * 480.0) * triW.x) - 0.5) * distFadeBw;}let bwAo3d = pier.ao;let bwShd3d = pier.shd;' +
    'let deepPocket = smoothstep(0.65, -0.45, hp.y) * smoothstep(3.35, 5.8, hp.z) * 0.14;let bwAo = clamp(bwAo3d * (0.84 + 0.16 * geomN.y) - deepPocket + (concMacro - 0.5) * 0.08, 0.34, 1.0);' +
    'let pitHole = smoothstep(0.32, 0.47, abs(coarseGravel)) * (0.48 + 0.52 * erodePatch) * distFadeBw;let windNormBw = clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0);' +
    'let effAmpBw = max(u.u_waveAmp, pow(max(0.0, windNormBw), 1.65) * 1.45);let calmScaleBw = smoothstep(0.14, 0.85, effAmpBw);let localWaveH = -mapLow(vec3<f32>(hp.x, 0.0, hp.z), u.u_time, effAmpBw);' +
    'let bwSwashWave = 0.5 + 0.5 * (sin(u.u_time * (1.20 + windNormBw * 0.45) + hp.x * 0.38 - hp.z * 0.42 + concMacro * 2.2) * 0.68 + sin(u.u_time * 2.05 - hp.x * 0.24 + hp.z * 0.65) * 0.32);' +
    'let bwSurge = smoothstep(0.22, 0.80, bwSwashWave) * calmScaleBw;let poreWick = (concMacro - 0.5) * 0.12 + coarseGravel * 0.07 + erodePatch * 0.05;let permReachY = -0.14 + min(0.18, effAmpBw * 0.11) + poreWick * 0.50;' +
    'let permWetBand = smoothstep(permReachY + 0.07, permReachY - 0.06, hp.y);let splashRunup = bwSurge * (0.06 + effAmpBw * (0.22 + windNormBw * 0.18)) * (0.65 + 0.55 * erodePatch);' +
    'let wetReachY = max(permReachY + 0.03, localWaveH + splashRunup + poreWick);var splashWetBand = smoothstep(wetReachY + 0.08, wetReachY - 0.03, hp.y);' +
    'let rainWet = smoothstep(0.10, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * (0.72 + 0.22 * erodePatch);splashWetBand = max(splashWetBand, rainWet);var wetBand = max(permWetBand, splashWetBand);' +
    'let capillaryRim = smoothstep(0.045, 0.0, abs(hp.y - (wetReachY + 0.015))) * (1.0 - permWetBand) * (0.50 + 0.40 * erodePatch);let splashZone = smoothstep(permReachY + 0.65, permReachY - 0.06, hp.y);' +
    'let tipWearMask = select(0.0, smoothstep(0.42, 0.92, geomN.y) * smoothstep(0.28, 0.72, concMacro + erodePatch * 0.35), matId > 1.5 && matId < 2.95 && hp.y > permReachY + 0.06);var aggSample = vec3<f32>(0.0, 0.5, 1.0);if (!LITE0) {' +
    'aggSample = gravelAggregateBw(uvTriXZ * 36.0 + vec2<f32>(hp.y * 16.0, -hp.y * 13.0));}var aggFine = vec3<f32>(0.0, 0.5, 1.0);if (!LITE0) {aggFine = gravelAggregateBw(uvTriXY * 78.0 - vec2<f32>(hp.z * 21.0, hp.y * 19.0));}' +
    'let aggMask = clamp(tipWearMask * 0.88 + erodePatch * 0.42 * distFadeBw + 0.14 * distFadeBw, 0.0, 1.0);var effloStreak = 0.0;if (LITE0) {' +
    'effloStreak = smoothstep(0.56, 0.88, noise(vec2<f32>(hp.x * 5.2 + hp.z * 3.8, hp.y * 1.35)) * 0.65 + concMacro * 0.35);}else {effloStreak = smoothstep(0.56, 0.88, fbm(vec2<f32>(hp.x * 5.2 + hp.z * 3.8, hp.y * 1.35)));}' +
    'let efflorescence = effloStreak * smoothstep(permReachY + 0.06, permReachY + 0.72, hp.y) * 0.24;var crackField = 0.0;if (LITE0) {crackField = 1.0 - abs(noise(uvTriXZ * 2.8 + uvTriXY * 2.2 + vec2<f32>(1.7, 4.3)) * 2.0 - 1.0);}' +
    'else {crackField = ridgedFbm(uvTriXZ * 2.8 + uvTriXY * 2.2 + vec2<f32>(1.7, 4.3));}let crackPatch = smoothstep(0.55, 0.82, warmShiftOrg);let crackLine = smoothstep(0.92, 0.985, crackField) * crackPatch * distFadeBw;' +
    'var rillWave = 0.0;if (LITE0) {rillWave = 1.0 - abs(noise(vec2<f32>(hp.x * 10.5 + concMacro * 2.5, hp.y * 2.1 + u.u_time * 1.25)) * 2.0 - 1.0);}var crevicePour = 0.0;if (LITE0) {' +
    'crevicePour = select(0.0, smoothstep(0.18, 0.68, fract(matId)) * smoothstep(0.55, 0.92, rillWave), matId >= 2.0);}else {' +
    'crevicePour = select(0.0, smoothstep(0.18, 0.68, fract(matId)) * smoothstep(0.45, 0.88, ridgedFbm(vec2<f32>(hp.x * 12.0, hp.y * 2.4 + u.u_time * 1.65))), matId >= 2.0);}var drainRill = 0.0;if (LITE0) {' +
    'drainRill = max(smoothstep(0.68, 0.94, rillWave), crevicePour * 0.92) * smoothstep(wetReachY + 0.58, wetReachY - 0.02, hp.y) * (1.0 - permWetBand) * calmScaleBw;}else {' +
    'drainRill = max(smoothstep(0.62, 0.90, ridgedFbm(vec2<f32>(hp.x * 9.5 + concMacro * 2.5, hp.y * 1.8))), crevicePour * 0.92) * smoothstep(wetReachY + 0.58, wetReachY - 0.02, hp.y) * (1.0 - permWetBand) * calmScaleBw;}' +
    'splashWetBand = clamp(max(splashWetBand, drainRill * 0.84), 0.0, 1.0);wetBand = max(permWetBand, splashWetBand);let moldSeam = crackLine * 0.55;' +
    'let wallJoint = select(smoothstep(0.022, 0.0, abs(fract(hp.x * 0.50) - 0.5)) * 0.42, 0.0, matId > 1.5);let pConGrid = vec2<f32>(fract(hp.x * 1.50) - 0.5, fract((hp.y + 0.2) * 1.65) - 0.5);' +
    'let pConHole = select(smoothstep(0.065, 0.035, length(pConGrid)) * step(0.15, hp.y), 0.0, matId > 1.5);var barnaclePatch = 0.0;if (LITE0) {' +
    'barnaclePatch = smoothstep(0.32, 0.72, noise(uvTriXZ * 6.5 + hp.y * 5.0) * 0.6 + concMacro * 0.4);}else {barnaclePatch = smoothstep(0.32, 0.72, fbm(uvTriXZ * 6.5 + hp.y * 5.0));}' +
    'let barnacleCell = (uvTriXZ + vec2<f32>(hp.y * 0.65, -hp.y * 0.55)) * 64.0;let bDist = length(fract(barnacleCell) - 0.5);let bRnd = hash21(floor(barnacleCell));' +
    'let barnacleBand = smoothstep(0.34, 0.0, abs(hp.y - (permReachY + 0.04))) + smoothstep(0.24, 0.0, abs(hp.y - (permReachY + 0.22))) * 0.45;' +
    'let barnacleCluster = smoothstep(0.44, 0.14, bDist) * step(0.34, bRnd) * clamp(barnacleBand, 0.0, 1.0) * barnaclePatch * distFadeBw;' +
    'let noriZone = smoothstep(permReachY + 0.06, permReachY - 0.24, hp.y) * smoothstep(0.28, 0.72, erodePatch * 0.6 + concToneOrg * 0.4);' +
    'let greenMossZone = smoothstep(0.28, 0.0, abs(hp.y - (permReachY - 0.03))) * smoothstep(0.32, 0.74, concMacro * 0.55 + warmShiftOrg * 0.45);var gritGrad = vec3<f32>(0.0);if (!LITE0) {let eGrit = 0.0045;' +
    'let gX = (noise((uvTriXZ + vec2<f32>(eGrit, 0.0)) * 210.0) * triW.y + noise((uvTriXY + vec2<f32>(eGrit * 0.85, 0.0)) * 210.0) * triW.z + noise((uvTriZY - vec2<f32>(eGrit * 0.35, 0.0)) * 210.0) * triW.x) - 0.5;' +
    'let gY = (noise(uvTriXZ * 210.0) * triW.y + noise((uvTriXY + vec2<f32>(0.0, eGrit)) * 210.0) * triW.z + noise((uvTriZY + vec2<f32>(0.0, eGrit)) * 210.0) * triW.x) - 0.5;' +
    'let gZ = (noise((uvTriXZ + vec2<f32>(0.0, eGrit)) * 210.0) * triW.y + noise((uvTriXY + vec2<f32>(eGrit * 0.35, 0.0)) * 210.0) * triW.z + noise((uvTriZY + vec2<f32>(eGrit * 0.85, 0.0)) * 210.0) * triW.x) - 0.5;' +
    'gritGrad = vec3<f32>(gX - fineSand, gY - fineSand, gZ - fineSand) * 4.45 + vec3<f32>(microGrit * 1.65, microGrit * 1.25, -microGrit * 1.65);}let aggBump = (aggSample.x * 0.36 + aggFine.x * 0.26) * aggMask;' +
    'let pitGrad = vec3<f32>(coarseGravel * 0.48 - pitHole * 0.68 + aggBump + barnacleCluster * 0.55, coarseGravel * 0.42 - pitHole * 0.56 + aggBump * 0.85, -coarseGravel * 0.48 - barnacleCluster * 0.55);' +
    'bn = normalize(bn + (gritGrad + pitGrad) * distFadeBw);let grainSelfAo = clamp(1.0 - pitHole * 0.42 + coarseGravel * 0.22 + fineSand * 0.16 + (aggSample.x - 0.35) * 0.24 * aggMask, 0.58, 1.18);' +
    'let lScale = select(1.0, 0.34 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.32);let saltSpeck = smoothstep(0.30, 0.47, abs(fineSand)) * 0.24 * distFadeBw;' +
    'let dryGreyConc = (vec3<f32>(0.68, 0.67, 0.65) - concMacro * 0.10 + coarseGravel * 0.16 + fineSand * 0.12 - pitHole * 0.18 - saltSpeck * 0.55) * grainSelfAo;' +
    'let warmOchreConc = (vec3<f32>(0.60, 0.55, 0.47) - concMacro * 0.09 + coarseGravel * 0.16 + fineSand * 0.12 - pitHole * 0.16) * grainSelfAo;' +
    'let darkAgedConc = (vec3<f32>(0.48, 0.47, 0.44) - erodePatch * 0.09 + coarseGravel * 0.15 - saltSpeck * 0.55) * grainSelfAo;var tetraConc = mix(dryGreyConc, darkAgedConc, erodePatch * 0.42);' +
    'tetraConc = mix(tetraConc, warmOchreConc, clamp(smoothstep(0.32, 0.74, warmShiftOrg) * 0.52 + splashZone * 0.32, 0.0, 0.72));' +
    'tetraConc = mix(tetraConc, dryGreyConc * 1.06, smoothstep(0.45, 0.88, concToneOrg) * (1.0 - splashZone * 0.45) * 0.50);' +
    'let rubbleStoneCol = mix(vec3<f32>(0.16, 0.18, 0.20), vec3<f32>(0.36, 0.34, 0.30), concMacro * 0.6 + coarseGravel * 0.8 + 0.5);let deckBrush = (noise(vec2<f32>(hp.x * 16.0, hp.z * 140.0)) - 0.5) * 0.08;' +
    'let deckStain = smoothstep(0.45, 0.82, fbm(hp.xz * 1.6 + vec2<f32>(2.3, 5.1))) * 0.16;' +
    'let deckWallCol = (vec3<f32>(0.58, 0.60, 0.63) - concMacro * 0.10 - deckStain + coarseGravel * 0.13 + fineSand * 0.11 + deckBrush) * grainSelfAo * select(1.0, 0.94, hp.y > 1.83);' +
    'var concBase = select(select(deckWallCol, tetraConc, matId > 1.5), rubbleStoneCol, matId > 2.5);let pebbleStoneCol = mix(vec3<f32>(0.34, 0.33, 0.31), vec3<f32>(0.74, 0.71, 0.65), fract(aggSample.y * 13.7));' +
    'let fineStoneCol = mix(vec3<f32>(0.40, 0.39, 0.37), vec3<f32>(0.72, 0.69, 0.63), fract(aggFine.y * 19.1));' +
    'let exposedAggCol = mix(mix(vec3<f32>(0.72, 0.71, 0.69), pebbleStoneCol, aggSample.x * 0.78), fineStoneCol, aggFine.x * 0.52);concBase = mix(concBase, exposedAggCol, aggMask * 0.68);' +
    'concBase = mix(concBase, vec3<f32>(0.95, 0.95, 0.93), efflorescence);concBase = concBase * (1.0 - moldSeam * 0.24 - wallJoint * 0.35 - pConHole * 0.48);' +
    'concBase = mix(concBase, vec3<f32>(0.42, 0.41, 0.39), clamp(pitHole * 0.48, 0.0, 0.65));let barnacleShellCol = mix(vec3<f32>(0.80, 0.78, 0.72), vec3<f32>(0.95, 0.93, 0.88), fract(bRnd * 19.3));' +
    'concBase = mix(concBase, barnacleShellCol, barnacleCluster * 0.90);let greenAlgaeCol = mix(vec3<f32>(0.10, 0.28, 0.05), vec3<f32>(0.24, 0.44, 0.08), coarseGravel + 0.5);' +
    'concBase = mix(concBase, greenAlgaeCol, greenMossZone * 0.86);concBase = mix(concBase, vec3<f32>(0.04, 0.08, 0.05), noriZone * 0.86);var bwSnow = 0.0;if (u.u_weatherB.x > 1.05) {let hvySn = smoothstep(1.05, 1.75, u.u_weatherB.x);' +
    'let driftN = concMacro * 0.65 + erodePatch * 0.35;bwSnow = smoothstep(0.08, 0.52, bn.y + (driftN - 0.44) * 0.38) * smoothstep(wetReachY - 0.18, wetReachY + 0.08, hp.y) * hvySn;' +
    'wetBand = max(wetBand * (1.0 - bwSnow * 0.94), smoothstep(0.04, 0.24, bwSnow) * (1.0 - smoothstep(0.24, 0.55, bwSnow)) * 0.72);' +
    'bn = normalize(mix(bn, normalize(vec3<f32>(bn.x * 0.32, max(0.38, bn.y), bn.z * 0.32)), bwSnow * 0.82));' +
    'concBase = mix(concBase, mix(vec3<f32>(0.68, 0.78, 0.94), vec3<f32>(0.98, 0.99, 1.0), clamp(0.38 + bn.y * 0.62, 0.0, 1.0)), smoothstep(0.06, 0.45, bwSnow) * 0.98);}let bwSun = max(dot(bn, sunDir), 0.0);' +
    'let skyFill = mix(vec3<f32>(0.52, 0.58, 0.66), horSky * 0.88 + vec3<f32>(0.36, 0.39, 0.42), 0.5 + 0.5 * bn.y) * select(1.0, 1.14, isSummerS);' +
    'let seaBounce = (baseSssCol * 0.52 + baseDeepWater * 0.60 + vec3<f32>(0.09, 0.15, 0.21) * lScale) * (1.0 - max(bn.y, 0.0)) * smoothstep(3.2, 0.0, hp.y);let directSunBw = sunCol * bwSun * (0.34 + 0.66 * bwShd3d) * 0.64;' +
    'let dryBw = concBase * (skyFill + seaBounce + directSunBw) * bwAo * lScale;let splashConc = concBase * mix(vec3<f32>(0.68, 0.69, 0.70), vec3<f32>(0.54, 0.55, 0.56), erodePatch * 0.6 + 0.2);' +
    'let splashWetBw = splashConc * (skyFill * 0.90 + seaBounce * 1.25 + directSunBw * 1.06) * bwAo * lScale;' +
    'let permWetBw = mix(concBase * vec3<f32>(0.34, 0.28, 0.19), vec3<f32>(0.07, 0.06, 0.03), 0.42) * (skyFill * 0.86 + seaBounce * 1.55 + directSunBw * 1.08) * bwAo * lScale;' +
    'var litConcBw = mix(dryBw, splashWetBw, splashWetBand * 0.82);litConcBw = litConcBw * (1.0 - capillaryRim * 0.14);litConcBw = mix(litConcBw, permWetBw, permWetBand * 0.88);' +
    'let wetFilm = clamp(permWetBand * 0.96 + splashWetBand * 0.72 + noriZone * 0.50, 0.0, 1.0);let baseSpecBw = ggxSpecBw(bn, -dir, sunDir, 0.88, 0.035) * 0.24;' +
    'let coatRoughBw = mix(0.18, 0.045, clamp(permWetBand * 0.9 + drainRill * 0.8, 0.0, 1.0));let coatSpecBw = ggxSpecBw(bn, -dir, sunDir, coatRoughBw, 0.022) * wetFilm * 1.85;' +
    'let pbrSpecBw = (baseSpecBw + coatSpecBw) * (0.28 + 0.72 * bwShd3d) * (1.0 - badSky * 0.78);var hlBwAdd = vec3<f32>(0.0);if (hlPower > 0.01) {let toBwHl = hp - hlOri;let dBwHl = length(toBwHl);' +
    'let lBwHl = -toBwHl / max(dBwHl, 0.001);let cosBwHl = dot(-lBwHl, hlAim);let coneBwHl = smoothstep(0.972, 0.996, cosBwHl) * 1.85 + smoothstep(0.89, 0.975, cosBwHl) * 0.24;let attBwHl = 1.0 / (1.0 + 0.036 * dBwHl * dBwHl);' +
    'let diffBwHl = max(dot(bn, lBwHl), 0.0) * (0.45 + 0.55 * bwAo);let specBwHl = (ggxSpecBw(bn, -dir, lBwHl, 0.88, 0.035) * 0.30 + ggxSpecBw(bn, -dir, lBwHl, coatRoughBw, 0.024) * wetFilm * 2.15);' +
    'hlBwAdd = hlCol * (concBase * mix(1.0, 0.48, wetFilm) * diffBwHl + vec3<f32>(specBwHl)) * coneBwHl * attBwHl;}' +
    'let wetGrainGlint = pow(max(dot(reflect(dir, bn), sunDir), 0.0), 180.0) * smoothstep(0.28, 0.48, abs(fineSand)) * wetFilm * (1.0 - badSky * 0.85) * 1.45;' +
    'let coatFresnel = (0.02 + 0.98 * pow(clamp(1.0 - max(dot(bn, -dir), 0.0), 0.0, 1.0), 5.0)) * (permWetBand * 0.62 + splashWetBand * 0.34) * lScale;var envReflBw = horSky;if (coatFresnel > 0.002) {' +
    'envReflBw = getUnifiedSky(reflect(dir, bn), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, LITE0);}col = litConcBw * (1.0 - coatFresnel * 0.35) + hlBwAdd + sunCol * (pbrSpecBw + wetGrainGlint) + envReflBw * coatFresnel;' +
    'let bwReachY = localWaveH + 0.04 + bwSurge * (0.14 + effAmpBw * (0.42 + windNormBw * 0.24));let bwDrainPat = smoothstep(0.26, 0.78, concMacro * 0.52 + erodePatch * 0.30 + abs(coarseGravel) * 0.56);' +
    'let bwSplash = smoothstep(0.22 + max(0.0, effAmpBw - 0.7) * 0.42, 0.0, abs(hp.y - bwReachY)) * smoothstep(0.22, 0.76, bwDrainPat + bwSurge * 0.24) * bwSurge * calmScaleBw;' +
    'let bwFoamCol = select(vec3<f32>(0.95, 0.98, 1.0), vec3<f32>(0.24, 0.34, 0.46), u.u_timeMode > 2.5);col = mix(col, mix(baseSssCol * 1.18, bwFoamCol, clamp(0.48 + bwSplash * 0.46, 0.0, 0.96)), clamp(bwSplash * 0.94, 0.0, 0.94));' +
    'let subDepthBw = max(0.0, localWaveH - hp.y);if (subDepthBw > 0.0) {let polSubBw = mix(1.0, 0.44, clamp(u.u_polarized, 0.0, 1.0));let optPathBw = subDepthBw / max(0.22, -dir.y);let refrShift = n.xz * subDepthBw * 0.45;' +
    'let hpRefr = vec3<f32>(hp.x + refrShift.x, hp.y, hp.z + refrShift.y);let subAbsorbBw = exp(-vec3<f32>(2.35, 0.94, 0.58) * optPathBw * polSubBw);' +
    'let caustUvBw = hpRefr.xz * 3.4 + vec2<f32>(hpRefr.y * 1.6 + u.u_time * 0.42, -u.u_time * 0.36);' +
    'let cR = pow(clamp((1.0 - abs(noise(caustUvBw + vec2<f32>(0.05, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * caustUvBw * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);' +
    'let cG = pow(clamp((1.0 - abs(noise(caustUvBw) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * caustUvBw * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);' +
    'let cB = pow(clamp((1.0 - abs(noise(caustUvBw - vec2<f32>(0.05, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * caustUvBw * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);' +
    'let caustNetBw = vec3<f32>(cR, cG, cB) * sunCol * max(0.18, bn.y * 0.7 + 0.3) * exp(-subDepthBw * 0.85) * (1.0 - badSky * 0.85) * 1.25;' +
    'let kelpSubBw = smoothstep(0.28, 0.74, fbm(hpRefr.xz * 2.6 + vec2<f32>(sin(u.u_time * 1.4 + hpRefr.z) * 0.18, 0.0)));let brownAlgaeCol = mix(vec3<f32>(0.18, 0.15, 0.06), vec3<f32>(0.06, 0.09, 0.04), fbm(hpRefr.xz * 5.2)) * lScale;' +
    'let subAlgaeCol = mix(col, brownAlgaeCol, clamp(0.45 + kelpSubBw * 0.48, 0.0, 0.90) * smoothstep(0.02, 0.22, subDepthBw)) + caustNetBw * 1.45;' +
    'let subLegCol = mix(mix(deepWater, sssCol * 0.68, 0.38) * lScale, subAlgaeCol * subAbsorbBw, clamp(exp(-optPathBw * 0.88 * polSubBw), 0.0, 0.94));' +
    'let subSurfRefl = refl * clamp(fresnel * 0.78 + 0.10, 0.0, 0.85) * mix(1.0, 0.18, clamp(u.u_polarized, 0.0, 1.0)) * smoothstep(0.0, 0.05, subDepthBw);' +
    'let laceMeniscus = ridgedFbm(vec2<f32>(hp.x * 7.5 + u.u_time * 0.45, hp.z * 7.5 - u.u_time * 0.35));' +
    'let meniscusFoam = smoothstep(0.052, 0.0, abs(subDepthBw - 0.012)) * smoothstep(0.24, 0.72, concMacro * 0.5 + laceMeniscus * 0.5) * 0.82;let waterContactAo = 1.0 - exp(-subDepthBw * 14.0) * 0.28;' +
    'col = mix(col, mix((subLegCol + subSurfRefl) * waterContactAo, bwFoamCol, meniscusFoam), smoothstep(0.0, 0.016, subDepthBw));}if (u.u_weatherA.z > 0.05) {let bwFogAmt = clamp(u.u_weatherA.z, 0.0, 1.0);' +
    'let hExp = exp(-max(0.0, hp.y + 0.4) * 0.65);let bwFogT = 1.0 - exp(-tBw * 0.012 * bwFogAmt * hExp);let bwFogCol = select(vec3<f32>(0.62, 0.72, 0.82), vec3<f32>(0.018, 0.030, 0.052), u.u_timeMode > 2.5);' +
    'col = mix(col, bwFogCol, clamp(bwFogT * 0.55, 0.0, 0.55));}}let maxSolidT = select(120.0, preTBw, preHitBw);let rawWindSp = abs(u.u_weatherB.y);let effAmpSp = max(u.u_waveAmp, pow(clamp(rawWindSp / 20.0, 0.0, 1.0), 1.65) * 1.45);' +
    'if (effAmpSp > 0.18 && dir.y < 0.22 && dir.z > 0.12) {let sprayInt = clamp((effAmpSp - 0.18) / 1.25, 0.0, 1.55);let mieSunSp = pow(max(dot(dir, sunDir), 0.0), 5.0) * (1.0 - badSky * 0.82);' +
    'let mistBaseCol = select(mix(horSky * 0.82, vec3<f32>(0.97, 0.99, 1.0), 0.76) + sunCol * (0.16 + mieSunSp * 0.48), vec3<f32>(0.16, 0.24, 0.36) * nightMoonMul, u.u_timeMode > 2.5);let zPlanes = array<f32, 3>(4.75, 6.15, 7.65);' +
    'for (var spL: i32 = 0;spL < 3;spL = spL + 1) {let fSp = f32(spL);let zPlane = zPlanes[spL];let tSp = (zPlane - ori.z) / max(0.14, dir.z);if (tSp > 0.5 && tSp < maxSolidT + 0.45) {let wSp = ori + dir * tSp;' +
    'if (wSp.y > -0.45 && wSp.y < 3.6) {let waveAtTetra = -mapLow(vec3<f32>(wSp.x, 0.0, zPlane + 0.8), u.u_time, effAmpSp);let waveHit = smoothstep(-0.22, 0.22 + effAmpSp * 0.25, waveAtTetra);' +
    'let burstSlot = floor((wSp.x + fSp * 0.7) / 2.08);let slotSeed = hash21(vec2<f32>(burstSlot, fSp * 7.3 + 2.1));let arcT = fract(u.u_time * (0.52 + slotSeed * 0.22) + slotSeed * 5.3);' +
    'let burstEnv = smoothstep(0.0, 0.24, arcT) * pow(max(0.0, 1.0 - smoothstep(0.22, 0.96, arcT)), 1.35) * waveHit;if (burstEnv > 0.02) {let baseH = max(-0.25, waveAtTetra * 0.65);' +
    'let apexH = (0.48 + sprayInt * 1.95) * (0.55 + slotSeed * 0.75) * (arcT * (1.42 - arcT * 0.85));let relY = wSp.y - baseH;let hNorm = clamp(relY / max(0.22, apexH), 0.0, 1.25);' +
    'let windShear = u.u_weatherB.y * 0.075 * pow(max(0.0, relY), 1.15) + (arcT - 0.2) * -0.35 * hNorm;let fanX = wSp.x - windShear;let jetCoord = vec2<f32>(fanX * (2.8 + fSp * 0.45) - relY * 0.38, relY * 0.76 - arcT * 2.5);' +
    'var sheetFingers = 0.0;if (LITE0) {sheetFingers = ridgedFbm(jetCoord);}else {sheetFingers = ridgedFbm(jetCoord) * 0.64 + ridgedFbm(OCT_ROT * jetCoord * 2.3) * 0.36;}' +
    'let tearMask = smoothstep(mix(0.60, 0.32, burstEnv * sprayInt), 0.88, sheetFingers);let mistCloud = fbm(vec2<f32>(fanX * 1.45 - u.u_time * u.u_weatherB.y * 0.06, relY * 1.25 - arcT * 1.4));' +
    'let mistVeil = smoothstep(0.32, 0.78, mistCloud) * smoothstep(1.22, 0.15, hNorm) * smoothstep(-0.15, 0.18, relY);let microGrid = vec2<f32>(fanX * 19.0 - relY * 4.5, relY * 4.4 - arcT * 9.0);let mCell = floor(microGrid);' +
    'let mRnd = hash21(mCell + fSp * 13.7);let mOff = fract(microGrid) - 0.5 - (vec2<f32>(hash21(mCell + 1.9), hash21(mCell + 6.4)) - 0.5) * 0.5;' +
    'let microPin = smoothstep(0.15, 0.02, length(mOff * vec2<f32>(1.6, 0.45))) * step(0.68, mRnd) * smoothstep(0.35, 0.75, sheetFingers);' +
    'let jetAlpha = (tearMask * 0.78 + microPin * 0.62) * smoothstep(1.12, 0.05, hNorm) * smoothstep(-0.10, 0.12, relY) * burstEnv;let mistAlpha = mistVeil * 0.40 * burstEnv;let hlSpCos = dot(normalize(wSp - hlOri), hlAim);' +
    'let hlSpAdd = hlCol * smoothstep(0.95, 0.995, hlSpCos) * 1.6 / (1.0 + 0.04 * tSp * tSp);col = mix(col, mistBaseCol + hlSpAdd, clamp(jetAlpha + mistAlpha, 0.0, 0.86));}}}}}if (u.u_weatherA.y > 0.05) {' +
    'let rainAmtSq = clamp(u.u_weatherA.y, 0.0, 2.0);let rColSq = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rColSq * 0.85, clamp(squallBand * rainAmtSq * 0.34, 0.0, 0.48));}let sunGlare = pow(max(dot(dir, sunDir), 0.0), 6.0) * (1.0 - badSky * 0.85) * select(0.08, 0.16, u.u_timeMode > 0.5 && u.u_timeMode < 2.5);' +
    'col = max(col + sunCol * sunGlare, vec3<f32>(0.0));return vec4<f32>(col, solidHitDist);}struct PierOut {@location(0) t: vec4<f32>, @location(1) n: vec4<f32>, @location(2) l: vec4<f32> };@fragment fn fs_pier(in: VsOut) -> PierOut {' +
    'let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));let isSummerS = (abs(u.u_season - 1.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);' +
    'let isWinterS = (abs(u.u_season - 3.0) < 0.2);let seasonSunY = select(select(select(0.30, 0.25, isAutumnS), 0.21, isWinterS), 0.36, isSummerS);let seasonSunX = select(select(0.32, 0.28, isSummerS), 0.36, isWinterS);' +
    'var sunDir = normalize(vec3<f32>(seasonSunX, seasonSunY, 0.90));if (u.u_timeMode > 2.5) {sunDir = normalize(vec3<f32>(-0.22, 0.26, 0.94));}else if (u.u_timeMode > 1.5) {sunDir = normalize(vec3<f32>(-0.30, 0.13, 0.94));}' +
    'else if (u.u_timeMode > 0.5) {sunDir = normalize(vec3<f32>(0.28, 0.15, 0.95));}let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;let fovScale = u.u_camPosFov.w;let eyeRad2 = dot(sp, sp);' +
    'let spEye = sp * (1.0 - 0.042 * eyeRad2);let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);let syPan = sin(camPanYaw);' +
    'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let r = resolvePier(ori, dir, uv.y, sunDir);var o: PierOut;' +
    'o.t = vec4<f32>(select(0.0, r.t, r.hit), 0.0, 0.0, 0.0);o.n = vec4<f32>(r.n, r.mat);o.l = vec4<f32>(r.ao, r.shd, 0.0, 1.0);return o;}';

  /* ==========================================================================
   * 5. Stage ③ 統合オーバーレイ (Three.js合成 + SPOT 0 ヘッドライト雨雪 + WGSL釣具)
   * ========================================================================== */
  /* ==========================================================================
   * 4-F. SPOT 4（黒潮・深淵水道）専用 Stage ① 背景＆水面 (fs_main)
   *      原本 SPOT4_ocean04.txt の磯・岬・海・渡船・イカ釣り船を同じ式で再現。
   *      磯と岬の探索は fs_land で保存し (landGeo)、ここでは読むだけにする。
   * ========================================================================== */
  var SPOT4_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 4.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;struct VsOut {@builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };' +
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));' +
    'let p = pts[vid];var out: VsOut;out.pos = vec4<f32>(p, 0.0, 1.0);out.v_uv = p * 0.5 + 0.5;return out;}@group(1) @binding(0) var u_reefH: texture_2d<f32>;@group(1) @binding(1) var u_capeH: texture_2d<f32>;' +
    '@group(2) @binding(0) var u_landT: texture_2d<f32>;@group(2) @binding(1) var u_landN: texture_2d<f32>;@group(2) @binding(2) var u_landL: texture_2d<f32>;const LITE4: bool = false;' +
    'const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);fn hash21(p: vec2<f32>) -> f32 {return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);}fn noise(p: vec2<f32>) -> f32 {' +
    'return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).r;}fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;let p2 = OCT_ROT * p;' +
    'let p3 = OCT_ROT * p2;return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.00048828125, 0.0).rg;' +
    'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0);let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0);let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
    'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn rotY3(a: f32) -> mat3x3<f32> {let c = cos(a);let s = sin(a);return mat3x3<f32>(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);}fn rotX3(a: f32) -> mat3x3<f32> {' +
    'let c = cos(a);let s = sin(a);return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);}fn rotZ3(a: f32) -> mat3x3<f32> {let c = cos(a);let s = sin(a);return mat3x3<f32>(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);}' +
    'fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 {let q = abs(p) - b;return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);}fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {return sdBox3(p, b) - r;}' +
    'fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 {let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));}' +
    'fn mapTosenBoat3D(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;let q = p;let bowT = clamp((q.x - 0.10) / 1.75, 0.0, 1.0);let halfW = 0.42 * (1.0 - pow(bowT, 1.38) * 0.96);' +
    'let keelY = -0.18 + pow(bowT, 1.55) * 0.28;let sheerY = 0.12 + pow(bowT, 1.75) * 0.36;let vPinch = clamp((sheerY - q.y) / max(0.06, sheerY - keelY), 0.0, 1.0);' +
    'let curW = max(0.010, halfW * (1.0 - pow(vPinch, 1.50) * (0.48 + bowT * 0.48)));let dHull = max(abs(q.x) - 1.85, max(abs(q.z) - curW, max(keelY - q.y, q.y - sheerY)));' +
    'let dBumper = sdRoundBox3(q - vec3<f32>(1.88, sheerY - 0.05, 0.0), vec3<f32>(0.08, 0.18, 0.09), 0.02);let tireX = clamp(round((q.x + 1.35) / 0.54) * 0.54 - 1.35, -1.35, 1.25);' +
    'let dFender = length(vec3<f32>(q.x - tireX, q.y - 0.04, abs(q.z) - (curW + 0.025))) - 0.065;let cabP = q - vec3<f32>(-0.12, sheerY + 0.16, 0.0);let cabTaper = clamp((cabP.y + 0.16) / 0.32, 0.0, 1.0);' +
    'let dCab = sdRoundBox3(cabP, vec3<f32>(0.48 - cabTaper * 0.08, 0.16, 0.25 - cabTaper * 0.03), 0.018);let dVisor = sdBox3(cabP - vec3<f32>(0.46, 0.14, 0.0), vec3<f32>(0.10, 0.012, 0.24));' +
    'let dFly = sdRoundBox3(q - vec3<f32>(-0.22, sheerY + 0.37, 0.0), vec3<f32>(0.24, 0.07, 0.17), 0.012);let dCanopy = sdBox3(q - vec3<f32>(-1.02, sheerY + 0.28, 0.0), vec3<f32>(0.48, 0.012, 0.30));' +
    'let dMast = sdCylY3(q - vec3<f32>(-0.20, sheerY + 0.54, 0.0), 0.016, 0.15);var dBest = min(min(min(dHull, dBumper), dFender), min(min(dCab, dVisor), min(dFly, min(dCanopy, dMast))));if (dBumper < dHull || dFender < dHull) {' +
    '*matId = 6.0;}else if (q.y < -0.02) {*matId = 2.0;}else if (abs(q.y - (sheerY - 0.055)) < 0.028) {*matId = 3.0;}if (min(dCab, dFly) < dHull) {' +
    'let isWin = (cabP.y > 0.01 && cabP.y < 0.11 && (cabP.x > 0.34 || (abs(cabP.z) > 0.20 && abs(cabP.x + 0.04) < 0.32 && fract((cabP.x + 0.38) * 6.5) > 0.24)));*matId = select(1.0, 5.0, isWin);}' +
    'if (min(dVisor, dCanopy) < min(dHull, dCab)) {*matId = 4.0;}if (dMast < min(dHull, dFly)) {*matId = 9.0;}return dBest;}fn calcTosenNormal3D(p: vec3<f32>) -> vec3<f32> {var m = 0.0;let e = vec2<f32>(0.010, 0.0);' +
    'let d0 = mapTosenBoat3D(p, &m);return normalize(vec3<f32>(mapTosenBoat3D(p + e.xyy, &m) - d0, mapTosenBoat3D(p + e.yxy, &m) - d0, mapTosenBoat3D(p + e.yyx, &m) - d0));}' +
    'fn mapSquidVessel3D(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;let q = p;let bowT = clamp((q.x - 0.08) / 1.78, 0.0, 1.0);let halfW = 0.44 * (1.0 - pow(bowT, 1.42) * 0.94);' +
    'let keelY = -0.20 + pow(bowT, 1.60) * 0.28;let sheerY = 0.13 + pow(bowT, 1.80) * 0.34;let vPinch = clamp((sheerY - q.y) / max(0.06, sheerY - keelY), 0.0, 1.0);' +
    'let curW = max(0.010, halfW * (1.0 - pow(vPinch, 1.50) * (0.48 + bowT * 0.46)));let dHull = max(abs(q.x) - 1.86, max(abs(q.z) - curW, max(keelY - q.y, q.y - sheerY)));let cabP = q - vec3<f32>(-0.38, sheerY + 0.18, 0.0);' +
    'let dCab = sdRoundBox3(cabP, vec3<f32>(0.38, 0.18, 0.24), 0.018);let dSpanker = max(abs(q.x + 1.52) - 0.24, max(abs(q.z) - 0.014, max(sheerY - q.y, q.y - (sheerY + 0.64))));' +
    'let dForeMast = sdCylY3(q - vec3<f32>(1.32, sheerY + 0.28, 0.0), 0.016, 0.28);let dMainMast = sdCylY3(q - vec3<f32>(-0.48, sheerY + 0.46, 0.0), 0.018, 0.24);' +
    'let dRail = sdBox3(q - vec3<f32>(0.02, sheerY + 0.48, 0.0), vec3<f32>(1.42, 0.014, 0.014));let lx = clamp(round((q.x + 1.25) / 0.19) * 0.19 - 1.25, -1.25, 1.40);' +
    'let dBulbs = length(vec3<f32>(q.x - lx, q.y - (sheerY + 0.45), abs(q.z) - 0.055)) - 0.032;var dBest = min(min(dHull, dCab), min(min(dSpanker, min(dForeMast, dMainMast)), min(dRail, dBulbs)));if (q.y < -0.02) {*matId = 2.0;}' +
    'else if (abs(q.y - (sheerY - 0.05)) < 0.028) {*matId = 3.0;}if (dCab < dHull) {*matId = select(1.0, 5.0, cabP.y > 0.02 && cabP.y < 0.12 && (cabP.x > 0.30 || abs(cabP.z) > 0.19));}if (dSpanker < dHull) {*matId = 8.0;}' +
    'if (min(dForeMast, min(dMainMast, dRail)) < min(dHull, dCab)) {*matId = 7.0;}if (dBulbs < min(dHull, dRail)) {*matId = 11.0;}return dBest;}fn calcSquidNormal3D(p: vec3<f32>) -> vec3<f32> {var m = 0.0;let e = vec2<f32>(0.010, 0.0);' +
    'let d0 = mapSquidVessel3D(p, &m);return normalize(vec3<f32>(mapSquidVessel3D(p + e.xyy, &m) - d0, mapSquidVessel3D(p + e.yxy, &m) - d0, mapSquidVessel3D(p + e.yyx, &m) - d0));}' +
    'fn mapSeaCore(p: vec3<f32>, time: f32, amp: f32, detail4: bool) -> f32 {let rawWind = abs(u.u_weatherB.y);let windNorm = clamp(rawWind / 20.0, 0.0, 1.0);let effAmp = max(amp, pow(max(0.0, windNorm), 1.65) * 1.45);' +
    'let calmDamp = smoothstep(0.08, 0.45, effAmp);let storm = clamp((effAmp - 0.95) / 2.4, 0.0, 1.0);let gustNoise = fbm(vec2<f32>(p.x * 0.014 - time * rawWind * 0.045, p.z * 0.022 + time * 0.08));' +
    'let gustMult = 1.0 + (gustNoise - 0.45) * 0.40 * windNorm;let baseOmega = mix(0.54, 0.46, storm) * (0.86 + 0.34 * windNorm);let g1 = sin(p.z * 0.018 + time * baseOmega * 0.36 + sin(p.x * 0.012) * 0.9);' +
    'let g2 = sin(p.z * 0.010 + time * baseOmega * 0.22 + 1.7);let setCycle = clamp((g1 * 0.55 + g2 * 0.45) * 0.5 + 0.5, 0.0, 1.0);let waveSet = mix(1.0, mix(0.84 + 0.28 * setCycle, 0.62 + 0.58 * setCycle, storm), calmDamp);' +
    'let shoalBoost = 1.0 + smoothstep(48.0, 14.0, p.z) * (0.24 + storm * 0.56) * calmDamp;let warp = (fbm(p.xz * 0.028) - 0.5) * (2.0 + windNorm * 1.0);let d1 = normalize(vec2<f32>(0.34 + windNorm * 0.16, 0.94));' +
    'let d2 = normalize(vec2<f32>(-0.42 - windNorm * 0.14, 0.91));let d3 = normalize(vec2<f32>(0.15, 0.99));let k1 = 0.132;let k2 = 0.228;let k3 = 0.068;let a1 = 0.52 * effAmp;let a2 = 0.31 * effAmp;let a3 = 0.34 * effAmp;' +
    'let qSteep = clamp(0.42 + windNorm * 0.28, 0.25, 0.78);let th1 = dot(d1, p.xz) * k1 + warp + time * baseOmega * 1.28;let th2 = dot(d2, p.xz) * k2 - warp * 0.65 + time * baseOmega * 1.62 + 1.1;' +
    'let th3 = dot(d3, p.xz) * k3 + time * baseOmega * 0.86 - 0.6;let gShift = d1 * (qSteep * a1 * cos(th1)) + d2 * (qSteep * 0.85 * a2 * cos(th2)) + d3 * (qSteep * 0.65 * a3 * cos(th3));let gp = p.xz - gShift;' +
    'let gth1 = dot(d1, gp) * k1 + warp + time * baseOmega * 1.28;let gth2 = dot(d2, gp) * k2 - warp * 0.65 + time * baseOmega * 1.62 + 1.1;let gth3 = dot(d3, gp) * k3 + time * baseOmega * 0.86 - 0.6;' +
    'let gerstnerH = a1 * sin(gth1) + a2 * sin(gth2) + a3 * sin(gth3);let reefRebound = sin(max(0.0, p.z - 16.0) * 0.28 - time * baseOmega * 1.05) * exp(-max(0.0, p.z - 16.0) * 0.055) * 0.22 * effAmp;' +
    'var h = (gerstnerH * 0.84 + reefRebound) * waveSet * shoalBoost * gustMult - 0.15;if (detail4 && (calmDamp > 0.03 || windNorm > 0.04)) {let windAdv = vec2<f32>(-time * rawWind * 0.055, time * (0.28 + rawWind * 0.040));' +
    'let wUv = vec2<f32>(p.x * 0.62 + u.u_lightB.x * 4.2, p.z * 0.92) + windAdv;' +
    'let smoothChop = fbm(wUv * 0.48) * 0.48 + fbm(OCT_ROT * wUv * 1.18 + vec2<f32>(-time * 0.24, time * 0.18)) * 0.30 + fbm(wUv * 2.45 - vec2<f32>(time * 0.48, -time * 0.36)) * 0.15 + fbm(OCT_ROT * wUv * 4.8 + vec2<f32>(time * 0.75, time * 0.58)) * 0.07;' +
    'let chopEnergy = smoothstep(0.02, 0.50, windNorm) * (0.24 + windNorm * 0.95) * gustMult;h = h + (smoothChop - 0.50) * min(0.48, max(effAmp, 0.18) * 0.20) * chopEnergy;}return p.y - h;}' +
    'fn calcCloudShadowSea(p: vec3<f32>, sunDir: vec3<f32>, time: f32, windX: f32, badSky: f32) -> f32 {let skyProj = p.xz + sunDir.xz * (420.0 / max(0.18, sunDir.y));' +
    'let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cUv = skyProj * 0.00082 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
    'let clDen = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;let clCov = smoothstep(mix(0.46, 0.14, badSky), mix(0.82, 0.52, badSky), clDen);return clamp(1.0 - clCov * 0.66, 0.30, 1.0);}' +
    'fn mapLow(p: vec3<f32>, time: f32, amp: f32) -> f32 {return mapSeaCore(p, time, amp, false);}fn mapHigh(p: vec3<f32>, time: f32, amp: f32) -> f32 {return mapSeaCore(p, time, amp, true);}' +
    'fn getSeaNormal(p: vec3<f32>, eps: f32, time: f32, amp: f32) -> vec3<f32> {if (LITE4) {let h0 = mapHigh(p, time, amp);let dx1 = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - h0;' +
    'let dz1 = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - h0;return normalize(vec3<f32>(dx1, eps, dz1));}let dx = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - mapHigh(vec3<f32>(p.x - eps, p.y, p.z), time, amp);' +
    'let dz = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - mapHigh(vec3<f32>(p.x, p.y, p.z - eps), time, amp);return normalize(vec3<f32>(dx, 2.0 * eps, dz));}fn seaBound(amp: f32) -> f32 {' +
    'let wN = clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0);let eA = max(amp, pow(max(0.0, wN), 1.65) * 1.45);let st = clamp((eA - 0.95) / 2.4, 0.0, 1.0);return 1.15 * eA * (1.0 + 0.25 * wN) * (1.24 + st * 0.56) + 0.03 + 0.10 * wN;}' +
    'fn raymarchSea(ori: vec3<f32>, dir: vec3<f32>, time: f32, amp: f32, pOut: ptr<function, vec3<f32>>) -> f32 {let hOri = mapLow(ori, time, amp);let mOri = select(ori, vec3<f32>(ori.x, ori.y + (0.65 - hOri), ori.z), hOri < 0.65);' +
    'let topY = seaBound(amp) - 0.15;var t = 0.5;if (mOri.y > topY) {if (dir.y > -0.0012) {*pOut = mOri + dir * 1550.0;return 1550.0;}t = max(0.5, (mOri.y - topY) / (-dir.y));}if (t >= 1550.0) {*pOut = mOri + dir * 1550.0;' +
    'return 1550.0;}var prevT = t;var hitSea = false;let marchSteps = select(140, 72, LITE4);for (var i: i32 = 0;i < marchSteps;i = i + 1) {t = t + max(select(0.22, 0.34, LITE4), t * select(0.038, 0.066, LITE4));if (t > 1550.0) {break;' +
    '}if (mapLow(mOri + dir * t, time, amp) <= 0.0) {hitSea = true;break;}prevT = t;}if (!hitSea) {if (LITE4 && dir.y < -0.0012) {let tPlane = clamp((mOri.y + 0.15) / (-dir.y), prevT, 1550.0);*pOut = mOri + dir * tPlane;return tPlane;}' +
    '*pOut = mOri + dir * 1550.0;return 1550.0;}var tLo = prevT;var tHi = t;var hLo = mapHigh(mOri + dir * tLo, time, amp);var hHi = mapHigh(mOri + dir * tHi, time, amp);if (hLo <= 0.0) {tHi = tLo;hHi = hLo;' +
    'tLo = max(0.5, tLo - max(0.22, tLo * 0.038));hLo = mapHigh(mOri + dir * tLo, time, amp);}if (hHi > 0.0) {tLo = tHi;hLo = hHi;tHi = tHi + max(0.22, tHi * 0.038);hHi = mapHigh(mOri + dir * tHi, time, amp);}' +
    'let refSteps = select(4, 2, LITE4);for (var j: i32 = 0;j < refSteps;j = j + 1) {let tMid = mix(tLo, tHi, clamp(hLo / max(1e-5, hLo - hHi), 0.06, 0.94));let hMid = mapHigh(mOri + dir * tMid, time, amp);if (hMid <= 0.0) {tHi = tMid;' +
    'hHi = hMid;}else {tLo = tMid;hLo = hMid;}}let tBest = mix(tLo, tHi, clamp(hLo / max(1e-5, hLo - hHi), 0.0, 1.0));*pOut = mOri + dir * tBest;return max(0.65, tBest);}fn voronoiRockBlock(uv: vec2<f32>) -> vec3<f32> {' +
    'let n = floor(uv);let f = fract(uv);var d1 = 8.0;var d2 = 8.0;var cellId = 0.0;for (var j: i32 = -1;j <= 1;j = j + 1) {for (var i: i32 = -1;i <= 1;i = i + 1) {let g = vec2<f32>(f32(i), f32(j));let c = n + g;' +
    'let rnd = hash21(c + vec2<f32>(4.1, 8.7));let o = vec2<f32>(hash21(c + vec2<f32>(1.7, 5.3)), hash21(c + vec2<f32>(7.9, 2.1))) * 0.72 + 0.14;let r = g + o - f;let d = dot(r, r);if (d < d1) {d2 = d1;d1 = d;cellId = rnd;}' +
    'else if (d < d2) {d2 = d;}}}let edgeDist = sqrt(max(0.0, d2)) - sqrt(max(0.0, d1));return vec3<f32>(cellId, edgeDist, sqrt(max(0.0, d1)));}fn getReefIsoSurfaceYCore(xzIn: vec2<f32>, highDetail: bool) -> f32 {' +
    'let xz = xzIn + vec2<f32>(1.15, 16.4);if (xz.y > 76.0 || xz.x < -14.0) {return -4.5;}let warp = vec2<f32>(fbm(xz * 0.16 + vec2<f32>(1.4, 3.2)), fbm(xz * 0.16 + vec2<f32>(5.1, 2.7))) - 0.5;let w = xz + warp * 1.25;' +
    'let edgeN = (fbm(w * 0.34 + vec2<f32>(2.3, 4.1)) - 0.5) * 1.65;let mVec = (w - vec2<f32>(5.2, 14.5)) * vec2<f32>(0.115, 0.095);let mAng = atan2(mVec.y, mVec.x);' +
    'let mJag = 1.02 + 0.15 * cos(mAng * 3.0 - 0.4) + 0.10 * sin(mAng * 4.0 + 1.1) + edgeN * 0.15;let mainMask = smoothstep(mJag + 0.24, mJag - 0.12, length(mVec));let cVec = (w - vec2<f32>(-0.9, 18.2)) * vec2<f32>(0.24, 0.28);' +
    'let chakaMask = smoothstep(1.12 + edgeN * 0.15, 0.42, length(cVec));let nearFootVec = (xzIn - vec2<f32>(-0.25, 18.2)) * vec2<f32>(0.16, 0.22);let nearFootMask = smoothstep(1.22 + edgeN * 0.12, 0.45, length(nearFootVec));' +
    'let wareChannel = exp(-(((w.x * 0.72 + (w.y - 25.5) * 0.68) * 1.20) * ((w.x * 0.72 + (w.y - 25.5) * 0.68) * 1.20)));let r1 = (w - vec2<f32>(10.2, 35.8)) * vec2<f32>(0.21, 0.30);let ang1 = atan2(r1.y, r1.x);' +
    'let polyJag1 = 0.80 + 0.18 * cos(ang1 * 3.0 + 0.7) + 0.12 * sin(ang1 * 4.0 - 1.2) + edgeN * 0.14;let rightCrag1 = smoothstep(polyJag1 + 0.28, polyJag1 - 0.14, length(r1));' +
    'let r2 = (w - vec2<f32>(6.4, 33.4)) * vec2<f32>(0.32, 0.42);let rightCrag2 = smoothstep(0.95 + edgeN * 0.14, 0.38, length(r2)) * 0.82;let rightReef = max(rightCrag1, rightCrag2);' +
    'let shimoriShelf = max(max(smoothstep(mJag + 0.78, mJag + 0.08, length(mVec)), smoothstep(polyJag1 + 0.80, polyJag1 + 0.10, length(r1))), smoothstep(1.55, 0.95, length(nearFootVec)));' +
    'let aboveMask = clamp(max(max(max(mainMask, chakaMask * 0.74), nearFootMask * 0.86), rightReef) - wareChannel * 0.94, 0.0, 1.0);if (aboveMask <= 0.001 && shimoriShelf <= 0.001) {return -4.5;}' +
    'let vorBlock = voronoiRockBlock(vec2<f32>(w.x * 0.52 + w.y * 0.22, w.y * 0.48 - w.x * 0.24));let subBlock = voronoiRockBlock(vec2<f32>(w.x * 1.15 - w.y * 0.52, w.y * 1.08 + w.x * 0.48));' +
    'let facetTilt = (vorBlock.x - 0.5) * 0.24 + (vorBlock.z - 0.38) * 0.16 + (subBlock.x - 0.5) * 0.07;let jointSeam = smoothstep(0.09, 0.0, vorBlock.y) * 0.20 + smoothstep(0.06, 0.0, subBlock.y) * 0.09;' +
    'let fracture1 = fbm(vec2<f32>(w.x * 0.72 - w.y * 0.38, w.y * 0.76 + w.x * 0.34));let fracture2 = fbm(OCT_ROT * w * 1.15 + vec2<f32>(2.4, 5.1));let jagDetail = select(0.5, fbm(w * 2.4 + vec2<f32>(1.9, 4.3)), highDetail);' +
    'let dipPlane = w.x * 0.14 - w.y * 0.12 + (vorBlock.x - 0.5) * 0.10;let benchTier = (floor(dipPlane * 1.35) + smoothstep(0.52, 1.0, fract(dipPlane * 1.35))) / 1.35;' +
    'let sharpCrack = pow(max(0.0, 1.0 - abs(noise(vec2<f32>(w.x * 1.25 + w.y * 0.72, w.y * 1.35 - w.x * 0.62)) * 2.0 - 1.0)), 8.0) * 0.12;' +
    'let standFlat = smoothstep(3.4, 1.0, length((xzIn - vec2<f32>(-0.25, 18.8)) * vec2<f32>(0.48, 0.56)));let poolBasin = smoothstep(0.42, 0.12, length((xzIn - vec2<f32>(2.25, 31.6)) * vec2<f32>(0.45, 0.55))) * 0.38;' +
    'let peakSlope = clamp(1.0 - length(r1) / max(0.2, polyJag1), 0.0, 1.0);let cragPeakBoost = rightReef * (peakSlope * 0.90 + (fracture1 - 0.4) * 0.22);' +
    'let rockTop = 2.82 + benchTier * 0.38 + facetTilt + (fracture1 - 0.45) * 0.24 + (fracture2 - 0.45) * 0.12 + (jagDetail - 0.5) * 0.07 + cragPeakBoost - jointSeam - sharpCrack - standFlat * 0.58 - poolBasin;' +
    'let chakaTop = 1.62 + facetTilt * 0.22 + (fracture1 - 0.45) * 0.16 - jointSeam * 0.20;let blendLow = clamp(max(chakaMask * (1.0 - mainMask * 0.80), nearFootMask * 0.65), 0.0, 1.0);' +
    'let targetTop = mix(rockTop, chakaTop, smoothstep(0.28, 0.82, blendLow));let shelfY = mix(-4.5, -0.78 + (fracture1 - 0.5) * 0.18, shimoriShelf);return mix(shelfY, targetTop, smoothstep(0.02, 0.32, aboveMask));}' +
    'fn calcReefIsoNormal(xz: vec2<f32>) -> vec3<f32> {let e = 0.036;let hL = getReefIsoSurfaceYCore(xz - vec2<f32>(e, 0.0), true);let hR = getReefIsoSurfaceYCore(xz + vec2<f32>(e, 0.0), true);' +
    'let hD = getReefIsoSurfaceYCore(xz - vec2<f32>(0.0, e), true);let hU = getReefIsoSurfaceYCore(xz + vec2<f32>(0.0, e), true);return normalize(vec3<f32>(hL - hR, 2.0 * e, hD - hU));}fn reefLow(xz: vec2<f32>) -> f32 {' +
    'let q = (xz - vec2<f32>(-16.0, 12.0)) * 50.0;if (q.x < 0.0 || q.y < 0.0 || q.x > 1948.0 || q.y > 948.0) {return -4.5;}let b = vec2<i32>(q);let f = fract(q);' +
    'let h0 = mix(textureLoad(u_reefH, b, 0).r, textureLoad(u_reefH, b + vec2<i32>(1, 0), 0).r, f.x);let h1 = mix(textureLoad(u_reefH, b + vec2<i32>(0, 1), 0).r, textureLoad(u_reefH, b + vec2<i32>(1, 1), 0).r, f.x);' +
    'return mix(h0, h1, f.y);}fn calcReefIsoShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {var res = 1.0;var t = 0.25;for (var i: i32 = 0;i < 6;i = i + 1) {let sp = ro + rd * t;let h = sp.y - reefLow(sp.xz);res = min(res, 2.6 * h / t);' +
    't = t + clamp(h, 0.25, 1.1);if (res < 0.12 || t > 6.5) {break;}}return clamp(0.38 + 0.62 * res, 0.38, 1.0);}fn ggxSpecReef(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);' +
    'let nDotH = max(dot(n, h), 0.0);let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001);let vDotH = max(dot(v, h), 0.0);let a = rough * rough;let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;' +
    'let dTerm = a2 / (3.14159265 * denom * denom + 1e-5);let k = (rough + 1.0) * (rough + 1.0) * 0.125;let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));' +
    'return (dTerm * gTerm * (f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0))) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;}fn getCapeGroundY(xz: vec2<f32>) -> f32 {let capeLine = -6.6 - (xz.y - 34.0) * 0.36 + sin(xz.y * 0.14) * 2.1;' +
    'let frontEdge = 29.5 + (xz.x + 13.0) * 0.72 + sin(xz.x * 0.35) * 2.4 + fbm(xz * 0.16) * 4.2;let zFade = smoothstep(frontEdge - 10.5, frontEdge + 7.5, xz.y) * smoothstep(158.0, 96.0, xz.y);' +
    'let ridge = fbm(xz * 0.09 + vec2<f32>(1.4, 2.8)) * 6.5;let jag1 = ridgedFbm(xz * 0.52 + vec2<f32>(3.1, 1.7));let jag2 = ridgedFbm(xz * 1.25 - vec2<f32>(1.9, 4.2));let crag = (jag1 * 1.85 + jag2 * 0.85);' +
    'let stepShelf = floor((ridge + jag1 * 1.45) * 1.15) * 0.36;let rawH = (ridge * 0.68 + crag * 0.62 + stepShelf) - (xz.x - capeLine) * 0.76;return mix(-12.0, rawH - 0.55, zFade);}' +
    'fn mapCape3D(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;if (p.x > 16.0 || p.z < 6.5 || p.z > 158.0 || p.y > 95.0) {return 3.4;}let groundY = getCapeGroundY(p.xz);return (p.y - groundY) * 0.52;}' +
    'fn calcCapeNormal3D(p: vec3<f32>) -> vec3<f32> {var m = 0.0;let d0 = mapCape3D(p, &m);let e = vec2<f32>(0.08, 0.0);' +
    'return normalize(vec3<f32>(mapCape3D(p + e.xyy, &m) - d0,mapCape3D(p + e.yxy, &m) - d0,mapCape3D(p + e.yyx, &m) - d0));}fn capeLow(xz: vec2<f32>) -> f32 {' +
    'let q = clamp((xz - vec2<f32>(-135.0, 14.0)) * 10.0, vec2<f32>(0.0), vec2<f32>(1528.0, 1448.0));let b = vec2<i32>(q);let f = fract(q);let h0 = mix(textureLoad(u_capeH, b, 0).r, textureLoad(u_capeH, b + vec2<i32>(1, 0), 0).r, f.x);' +
    'let h1 = mix(textureLoad(u_capeH, b + vec2<i32>(0, 1), 0).r, textureLoad(u_capeH, b + vec2<i32>(1, 1), 0).r, f.x);return mix(h0, h1, f.y);}struct LandHit {kind: f32, t: f32, shd: f32, n: vec3<f32> };' +
    'fn resolveLand(ori: vec3<f32>, dir: vec3<f32>, sunDir: vec3<f32>) -> LandHit {var o: LandHit;o.kind = 0.0;o.t = 0.0;o.shd = 1.0;o.n = vec3<f32>(0.0, 1.0, 0.0);var tR = 0.35;var hitR = false;' +
    'if (dir.y < 0.24 && dir.y > -0.98 && dir.x > -0.98) {var prevT = tR;for (var i: i32 = 0;i < 96;i = i + 1) {let rp = ori + dir * tR;if (rp.y < -2.6 || rp.z > 56.0 || (rp.y > 4.2 && dir.y > -0.01)) {break;}' +
    'let diffY = rp.y - reefLow(rp.xz);if (diffY <= 0.025) {hitR = true;var a = prevT;var b = tR;let pa = ori + dir * a;let pb = ori + dir * b;var fa = pa.y - getReefIsoSurfaceYCore(pa.xz, true);' +
    'var fb = pb.y - getReefIsoSurfaceYCore(pb.xz, true);if (fa <= 0.0) {tR = a;}else if (fb > 0.0) {tR = b;}else {for (var k: i32 = 0;k < 3;k = k + 1) {let tm = mix(a, b, clamp(fa / max(1e-5, fa - fb), 0.08, 0.92));' +
    'let pm = ori + dir * tm;let fm = pm.y - getReefIsoSurfaceYCore(pm.xz, true);if (fm <= 0.0) {b = tm;fb = fm;}else {a = tm;fa = fm;}}tR = mix(a, b, clamp(fa / max(1e-5, fa - fb), 0.0, 1.0));}break;}prevT = tR;' +
    'tR = tR + max(0.032, diffY * 0.44);}}var tC = 5.5;var hitC = false;if (dir.x < 0.95 && dir.y > -0.96 && dir.z > 0.08) {tC = max(14.0, (19.0 - ori.z) / dir.z);var prevC = tC;for (var i: i32 = 0;i < 64;i = i + 1) {' +
    'let cp = ori + dir * tC;if (cp.y < -6.5 || cp.x > 18.0 || cp.z > 132.0 || (hitR && tC > tR)) {break;}let cd = select((cp.y - capeLow(cp.xz)) * 0.52, 3.4, cp.x > 16.0 || cp.y > 95.0);if (cd < 0.075) {hitC = true;var tLoC = prevC;' +
    'var tHiC = tC;for (var bi: i32 = 0;bi < 2;bi = bi + 1) {let tMidC = (tLoC + tHiC) * 0.5;let mp = ori + dir * tMidC;if (mp.y < capeLow(mp.xz)) {tHiC = tMidC;}else {tLoC = tMidC;}}tC = (tLoC + tHiC) * 0.5;break;}prevC = tC;' +
    'let grazeC = max(0.0, tC - 36.0) * 0.011;let minStepC = select(0.55 + grazeC, 0.14 + grazeC, cd < 2.40);tC = tC + max(minStepC, cd * select(0.84, 0.68, cd < 2.40));if (tC > 132.0) {break;}}}if (hitC && (!hitR || tC < tR)) {' +
    'let cp = ori + dir * tC;o.kind = 2.0;o.t = tC;o.n = calcCapeNormal3D(cp);let p1 = cp + sunDir * 0.95;let p2 = cp + sunDir * 2.20;' +
    'o.shd = clamp(min((p1.y - getCapeGroundY(p1.xz)) * 0.72 / 0.95, (p2.y - getCapeGroundY(p2.xz)) * 0.72 / 2.20) * 1.35 + 0.25, 0.24, 1.0);}else if (hitR) {let hp = ori + dir * tR;o.kind = 1.0;o.t = tR;o.n = calcReefIsoNormal(hp.xz);' +
    'o.shd = calcReefIsoShadow(hp + o.n * 0.04, sunDir);}return o;}fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32) -> vec3<f32> {' +
    'let pureFog0 = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);let y = max(e.y, 0.0);let isSnowW = (u.u_weatherB.x > 0.5);var zenith = vec3<f32>(0.032, 0.155, 0.485);var horizon = vec3<f32>(0.46, 0.72, 0.92);' +
    'var sunCol = vec3<f32>(1.08, 0.96, 0.80);let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonNightLum = select(0.0, pow(max(0.0, moonNightIllum), 2.1), moonNightIllum > 1e-4);' +
    'if (timeMode > 2.5) {let skyMoonK = mix(0.12, 0.72, moonNightLum);zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);' +
    'horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);}else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32);' +
    'horizon = vec3<f32>(1.12, 0.44, 0.12);sunCol = vec3<f32>(1.15, 0.54, 0.18);}else if (timeMode > 0.5) {zenith = vec3<f32>(0.075, 0.245, 0.62);horizon = vec3<f32>(1.08, 0.66, 0.36);sunCol = vec3<f32>(1.10, 0.80, 0.52);}' +
    'if (isSnowW && timeMode < 2.5) {zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75);horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80);}let optRay = 1.0 - exp(-y * 4.8);var midSky = mix(horizon, zenith, 0.46);' +
    'if (timeMode > 0.5 && timeMode <= 2.5) {let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));}' +
    'var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0);let mieForward = pow(max(0.0, sDot), 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;' +
    'sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), exp(-y * 22.0) * (1.0 - badSky * 0.55) * 0.18);if (timeMode <= 2.5) {let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
    'let sunCorona = (pow(max(0.0, sDot), 16.0) * 0.14 + pow(max(0.0, sDot), 140.0) * 0.55 + pow(max(0.0, sDot), 900.0) * 2.2) * (1.0 - badSky * 0.92);sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);}else {' +
    'let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
    'let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);' +
    'let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0;let cell1 = floor(starGrid1);let rnd1 = hash21(cell1);' +
    'let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7;' +
    'let cell2 = floor(starGrid2);let rnd2 = hash21(cell2);let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);' +
    'let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, fract(rnd1 * 37.3 + rnd2 * 19.1)));let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);' +
    'sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * (0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2)) * starElev;}if (e.y > 0.012) {let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);' +
    'let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'sky = mix(sky, select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5), cirrusWisp * 0.26);' +
    'let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;let clDensity = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;' +
    'let sunStepUv = cUv + sunDir.xz * 0.045;let clTrans = exp(-max(0.0, (fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32) - clDensity + 0.18) * 4.2);' +
    'let silverLining = (pow(max(0.0, sDot), 5.0) * 0.42 + pow(max(0.0, sDot), 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);' +
    'let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);' +
    'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
    'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));if (timeMode > 2.5) {clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum;' +
    'clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum;}var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.14, 0.0, 1.0));if (badSky > 0.1) {clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92);}' +
    'sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));if (timeMode <= 2.5 && sDot > 0.35 && badSky < 0.82) {var shaftAcc = 0.0;for (var gi: i32 = 1;gi <= 6;gi = gi + 1) {' +
    'let gt = f32(gi) / 6.0;let gUv = mix(cUv, cUv + sunDir.xz * 0.14, gt);let gDen = fbm(gUv * 2.2) * 0.68 + ridgedFbm(gUv * 3.9) * 0.32;shaftAcc = shaftAcc + (1.0 - smoothstep(0.42, 0.72, gDen)) * (1.0 - gt * 0.5);}' +
    'let shaftBeam = (shaftAcc / 6.0) * pow(max(0.0, sDot), 4.5) * smoothstep(0.32, 0.02, e.y) * (1.0 - clMask * 0.65) * (1.0 - badSky);sky = sky + sunCol * shaftBeam * select(0.14, 0.28, timeMode > 0.5);}}' +
    'var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) {overcastBase = vec3<f32>(0.025, 0.04, 0.07);}sky = mix(sky, overcastBase, badSky * 0.78);if (pureFog0 > 0.05) {' +
    'let fogAmt = clamp(pureFog0, 0.0, 1.0);let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));' +
    'let sunGlowFog = (pow(max(0.0, sDot), 4.0) * 0.18 + pow(max(0.0, sDot), 16.0) * 0.14) * (1.0 - fogAmt * 0.45);var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;if (timeMode > 1.5 && timeMode <= 2.5) {' +
    'fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;}else if (timeMode > 2.5) {fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4;}sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));' +
    '}return sky;}fn ggxSeaSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0);let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001);' +
    'let vDotH = max(dot(v, h), 0.0);let a = rough * rough;let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;let dTerm = a2 / (3.14159265 * denom * denom + 1e-6);let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
    'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));return (dTerm * gTerm * (f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0))) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;}' +
    '@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));' +
    'let pureFog0 = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);let seaCond0 = u.u_skyTwilight.w;' +
    'let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + pureFog0 * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);let isSummerS = (abs(u.u_season - 1.0) < 0.2);' +
    'let isAutumnS = (abs(u.u_season - 2.0) < 0.2);let isWinterS = (abs(u.u_season - 3.0) < 0.2);let seasonSunY = select(select(select(0.30, 0.25, isAutumnS), 0.21, isWinterS), 0.36, isSummerS);' +
    'let seasonSunX = select(select(0.32, 0.28, isSummerS), 0.36, isWinterS);var sunDir = normalize(vec3<f32>(seasonSunX, seasonSunY, 0.90));' +
    'var sunCol = select(vec3<f32>(4.60, 4.30, 3.80), vec3<f32>(4.20, 4.05, 3.85), isWinterS) * select(1.14, 1.48, isSummerS);let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);' +
    'let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);let nightMoonMul = select(1.0, 0.09 + 0.58 * moonBrightNight, u.u_timeMode > 2.5);if (u.u_timeMode > 2.5) {' +
    'sunDir = normalize(vec3<f32>(-0.22, 0.26, 0.94));sunCol = vec3<f32>(0.62, 0.72, 0.92) * (0.06 + 0.68 * moonBrightNight);}else if (u.u_timeMode > 1.5) {sunDir = normalize(vec3<f32>(-0.30, 0.13, 0.94));' +
    'sunCol = vec3<f32>(3.45, 1.52, 0.48);}else if (u.u_timeMode > 0.5) {sunDir = normalize(vec3<f32>(0.28, 0.15, 0.95));sunCol = vec3<f32>(3.05, 2.18, 1.38);}let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;' +
    'let basePitch = u.u_camAim.y;let fovScale = u.u_camPosFov.w;let spEye = sp * (1.0 - 0.042 * dot(sp, sp));let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);' +
    'let syPan = sin(camPanYaw);let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let hlPower = max(0.0, u.u_hlWorld.w);let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);' +
    'let hlAim = normalize(vec3<f32>(syPan, basePitch - 0.03, cyPan));let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;let wSpX = (dir.x / max(0.28, dir.z)) * 2.6143791;var solidHitDist = 1550.0;' +
    'var col = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);let horSky = getUnifiedSky(vec3<f32>(dir.x, 0.002, dir.z), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'if (dir.y >= -0.004 && dir.y < 0.16 && wSpX < -0.25) {let islFade = smoothstep(-0.25, -0.55, wSpX) * smoothstep(-2.4, -1.6, wSpX);' +
    'let islRidge = fbm(vec2<f32>(wSpX * 1.6 + 2.4, 1.5)) * 0.65 + ridgedFbm(vec2<f32>(wSpX * 3.2, 4.1)) * 0.35;let islH = (0.012 + islRidge * 0.044) * islFade;if (dir.y < islH) {' +
    'let islSlope = clamp((islH - dir.y) / max(0.002, islH), 0.0, 1.0);var islCol = mix(vec3<f32>(0.18, 0.28, 0.38), vec3<f32>(0.10, 0.17, 0.24), islSlope);if (u.u_timeMode > 2.5) {islCol = islCol * 0.15 * nightMoonMul;}' +
    'col = mix(islCol, horSky * 0.96, clamp(0.56 + badSky * 0.28 + pureFog0 * 0.34, 0.48, 0.98));}}let lhX = -0.62;let lhActive = clamp(select(0.0, 1.0, u.u_timeMode > 1.5) + badSky * 0.65, 0.0, 1.0);' +
    'if (abs(wSpX - lhX) < 0.014 && dir.y >= 0.024 && dir.y < 0.068) {let lhH = (dir.y - 0.024) / 0.044;let dxLh = wSpX - lhX;let lhW = select(mix(0.0065, 0.0038, lhH), 0.0046, lhH >= 0.78);if (abs(dxLh) < lhW) {' +
    'let isBand = (lhH > 0.30 && lhH < 0.56);var lhCol = select(select(vec3<f32>(0.94, 0.95, 0.96), vec3<f32>(0.12, 0.14, 0.18), isBand), vec3<f32>(1.0, 0.94, 0.64) * 2.2, lhH >= 0.78 && lhActive > 0.2);' +
    'if (u.u_timeMode > 2.5 && lhH < 0.78) {lhCol = lhCol * 0.24 * nightMoonMul;}col = mix(lhCol, horSky * 0.94, 0.38 + pureFog0 * 0.44);}}let pix = vec2<i32>(in.pos.xy);let landT = textureLoad(u_landT, pix, 0).r;' +
    'let landN = textureLoad(u_landN, pix, 0);let landShd = textureLoad(u_landL, pix, 0).r;let hitReefRock = landT > 0.0 && landN.w < 1.5;let hitCape = landT > 0.0 && landN.w > 1.5;let tReefRock = select(0.35, landT, hitReefRock);' +
    'let tCape = select(5.5, landT, hitCape);var n = vec3<f32>(0.0, 1.0, 0.0);var waveH = -0.15;var fresnel = 0.0;var refl = horSky;var waterHitDist = 999.0;' +
    'let baseDeepWater = select(vec3<f32>(0.0002, 0.009, 0.028), vec3<f32>(0.0001, 0.003, 0.011) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let baseSssCol = select(vec3<f32>(0.002, 0.072, 0.115), vec3<f32>(0.001, 0.024, 0.048) * nightMoonMul, u.u_timeMode > 2.5);var deepWater = baseDeepWater;var sssCol = baseSssCol;' +
    'var foamCol = select(vec3<f32>(0.97, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5);var foamMask = 0.0;if (dir.y < 0.045 && (!hitReefRock || (ori + dir * tReefRock).y < 1.35)) {var p = vec3<f32>(0.0);' +
    'let dist = raymarchSea(ori, dir, u.u_time, u.u_waveAmp, &p);waterHitDist = dist;waveH = p.y;let relP = p - ori;let stormN = clamp((u.u_waveAmp - 1.6) / 2.4, 0.0, 1.0);' +
    'let eps = max(mix(0.016, 0.042, stormN), dot(relP, relP) * mix(0.00008, 0.00018, stormN));n = getSeaNormal(p, eps, u.u_time, u.u_waveAmp);let rawWindSea = abs(u.u_weatherB.y);let windNormSea = clamp(rawWindSea / 20.0, 0.0, 1.0);' +
    'let effAmpSea = max(u.u_waveAmp, pow(max(0.0, windNormSea), 1.65) * 1.45);let wDrift1 = vec2<f32>(-u.u_time * rawWindSea * 0.038, u.u_time * (0.11 + rawWindSea * 0.015));' +
    'let texN1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p.xz * vec2<f32>(1.35, 1.85) + wDrift1) * 0.012, 0.0).rgb - 0.5;' +
    'let texN2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * p.xz * vec2<f32>(2.9, 3.8) - wDrift1 * 0.85) * 0.018, 0.0).rgb - 0.5;var nearRipSlope = vec2<f32>(0.0);if (dist < 48.0) {' +
    'let texN3 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p.xz * 7.8 + vec2<f32>(u.u_time * 0.48, -u.u_time * 0.34)) * 0.024, 0.0).rgb - 0.5;' +
    'let texN4 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * p.xz * 15.5 - vec2<f32>(u.u_time * 0.38, u.u_time * 0.28)) * 0.028, 0.0).rgb - 0.5;nearRipSlope = (texN3.rb * 0.046 + texN4.rg * 0.030) * exp(-dist * 0.045);}' +
    'let slickField = fbm(vec2<f32>(p.x * 0.012 + fbm(p.xz * 0.025) * 1.8, p.z * 0.032 - u.u_time * 0.015));let currentSlick = 1.0 - smoothstep(0.46, 0.54, abs(slickField - 0.50)) * 0.65 * (1.0 - smoothstep(0.5, 1.6, u.u_waveAmp));' +
    'var rainRipSlope = vec2<f32>(0.0);if (u.u_weatherA.y > 0.05 && dist < 38.0) {let rDropUv = p.xz * 6.5;let rCell = floor(rDropUv);let rF = fract(rDropUv) - 0.5;let rSeed = hash21(rCell);' +
    'let rPhase = fract(u.u_time * 2.4 + rSeed * 19.7);let rDist = length(rF - (vec2<f32>(hash21(rCell + 3.1), hash21(rCell + 7.4)) - 0.5) * 0.45);' +
    'let ring = sin((rDist - rPhase * 0.44) * 58.0) * exp(-abs(rDist - rPhase * 0.44) * 26.0) * (1.0 - rPhase) * step(0.45, rSeed);' +
    'rainRipSlope = normalize(rF + vec2<f32>(1e-4)) * ring * clamp(u.u_weatherA.y, 0.0, 1.8) * 0.14 * exp(-dist * 0.06);}let capUv1 = p.xz * vec2<f32>(2.4, 3.1) + vec2<f32>(u.u_time * (0.32 + rawWindSea * 0.04), -u.u_time * 0.26);' +
    'let capUv2 = OCT_ROT * p.xz * vec2<f32>(4.8, 5.6) + vec2<f32>(-u.u_time * 0.28, u.u_time * (0.38 + rawWindSea * 0.05));' +
    'let capGrad1 = vec2<f32>(fbm(capUv1 + vec2<f32>(0.06, 0.0)) - fbm(capUv1 - vec2<f32>(0.06, 0.0)), fbm(capUv1 + vec2<f32>(0.0, 0.06)) - fbm(capUv1 - vec2<f32>(0.0, 0.06))) * 2.4;var capGrad2 = vec2<f32>(0.0);if (!LITE4) {' +
    'capGrad2 = vec2<f32>(fbm(capUv2 + vec2<f32>(0.04, 0.0)) - fbm(capUv2 - vec2<f32>(0.04, 0.0)), fbm(capUv2 + vec2<f32>(0.0, 0.04)) - fbm(capUv2 - vec2<f32>(0.0, 0.04))) * 1.8;}' +
    'let ripGain = (0.12 + pow(max(0.0, windNormSea), 0.80) * 1.25) * currentSlick;' +
    'let fineSlope = ((texN1.rg * 0.15 + texN2.gb * 0.11 + (capGrad1 + capGrad2) * 0.18) * exp(-dist * 0.0065) + nearRipSlope * 1.25) * ripGain + rainRipSlope;n = normalize(n + vec3<f32>(fineSlope.x, 0.0, fineSlope.y));' +
    'let cosTheta = clamp(max(dot(n, -dir), 0.0), 0.0, 1.0);fresnel = clamp((0.02 + 0.98 * pow(max(0.0, 1.0 - cosTheta), 4.6)), 0.0, 0.96);refl = getUnifiedSky(reflect(dir, n), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'let reefBedY = reefLow(p.xz);let capeBedY = select(-12.0, capeLow(p.xz), p.x < 14.0 && p.z > 14.0 && p.z < 148.0);let combinedBedY = max(reefBedY, capeBedY);let bedDepthC = max(0.04, waveH - combinedBedY);' +
    'let litBedC = select(1.0, 0.25, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);let refrRayC = refract(dir, n, 0.75);let bedUvC = (p.xz + refrRayC.xz * (0.28 + bedDepthC * 0.22)) * 0.78;' +
    'let kelpMaskC = smoothstep(0.32, 0.78, fbm(bedUvC * 2.6 + vec2<f32>(sin(u.u_time * 1.55 + p.x * 0.85) * 0.20, 0.0)));let cUvR = bedUvC * 4.0 + vec2<f32>(u.u_time * 0.38, -u.u_time * 0.31);' +
    'let seaCaustC = pow(clamp((1.0 - abs(noise(cUvR) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUvR * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.6);' +
    'var seaFloorCol = (mix(vec3<f32>(0.16, 0.20, 0.16), vec3<f32>(0.05, 0.11, 0.05), kelpMaskC * 0.90) + vec3<f32>(0.42, 0.65, 0.62) * seaCaustC * 1.25) * litBedC;let polBoostC = mix(1.0, 0.34, clamp(u.u_polarized, 0.0, 1.0));' +
    'let abyssDrop = smoothstep(1.2, 4.8, bedDepthC);let bedVisC = clamp(exp(-bedDepthC * 0.52 * polBoostC) * (1.0 - abyssDrop * 0.85), 0.0, 0.94);' +
    'deepWater = mix(deepWater, seaFloorCol * exp(-vec3<f32>(0.58, 0.18, 0.09) * bedDepthC), bedVisC);var volShaftAdd = vec3<f32>(0.0);if (dist < 110.0 && u.u_timeMode <= 2.5) {' +
    'let sunUnder = normalize(vec3<f32>(sunDir.x * 0.75, max(0.28, sunDir.y), sunDir.z * 0.75));let volSteps = select(8, 3, LITE4);for (var vi: i32 = 0;vi < volSteps;vi = vi + 1) {let dStep = 0.35 + f32(vi) * 0.65;' +
    'let vp = p + refrRayC * dStep;let rayProj = vp.xz - sunUnder.xz * (dStep / max(0.32, sunUnder.y));let cUv0 = rayProj * 0.65 + vec2<f32>(u.u_time * 0.36, -u.u_time * 0.28);' +
    'let cBeam = pow(clamp((1.0 - abs(noise(cUv0) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUv0 * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 3.0);volShaftAdd = volShaftAdd + vec3<f32>(0.015, 0.14, 0.24) * cBeam * exp(-dStep * 0.42);}' +
    'volShaftAdd = volShaftAdd * sunCol * 0.032 * (1.0 - badSky * 0.85) * exp(-dist * 0.014) * mix(0.45, 1.0, clamp(u.u_polarized, 0.0, 1.0));}let polCut = clamp(u.u_polarized, 0.0, 1.0);' +
    'let crestHeight = clamp((waveH + 0.15) / max(0.15, u.u_waveAmp), -1.0, 1.2);let selfShadow = clamp(0.12 + 0.88 * smoothstep(-0.88, 0.54, crestHeight), 0.08, 1.0);let slopeSun = clamp(0.38 + 0.62 * dot(n, sunDir), 0.15, 1.12);' +
    'let mieFwd = pow(max(0.0, dot(dir, sunDir) * 0.5 + 0.5), 2.4) * (1.0 - badSky * 0.72);let waveSss = sssCol * (0.025 + 0.48 * smoothstep(0.12, 0.88, crestHeight) * (0.45 + 0.95 * mieFwd)) * (1.0 - abyssDrop * 0.35);' +
    'var sea = mix(deepWater * selfShadow * slopeSun + waveSss + volShaftAdd, refl * 0.74, clamp(fresnel * mix(0.68, 0.22, polCut) + 0.015, 0.0, 0.86));' +
    'let distRough = clamp(0.024 + (1.0 - exp(-dist * 0.0038)) * 0.16 + (1.0 - currentSlick) * 0.035, 0.020, 0.24);let halfSun = normalize(sunDir - dir);let nStretch = normalize(vec3<f32>(n.x * 1.30, n.y, n.z * 0.46));' +
    'let pathAlign = max(dot(nStretch, halfSun), 0.0);let gA = noise(OCT_ROT * p.xz * 7.5 + vec2<f32>(u.u_time * 0.95, -u.u_time * 0.75));let gB = noise(OCT_ROT * OCT_ROT * p.xz * 12.5 + vec2<f32>(-u.u_time * 0.80, u.u_time * 1.05));' +
    'let facetPop = smoothstep(0.70, 0.96, gA * gB * 1.72) * exp(-dist * 0.0045) * smoothstep(0.02, 0.30, windNormSea);' +
    'let diamondSpark = pow(max(0.0, facetPop), 2.5) * pow(max(0.0, pathAlign), 72.0) * 1.45 + pow(max(0.0, facetPop), 3.2) * pow(max(0.0, pathAlign), 22.0) * 0.32;' +
    'let cloudShdSea = calcCloudShadowSea(p, sunDir, u.u_time, u.u_weatherB.y, badSky);' +
    'let oceanBrdf = ggxSeaSpec(n, -dir, sunDir, distRough, 0.022) * 0.58 + pow(max(dot(n, halfSun), 0.0), 480.0) * (0.9 + facetPop * 2.2) + diamondSpark;' +
    'sea = sea * (0.54 + 0.46 * cloudShdSea) + sunCol * cloudShdSea * oceanBrdf * (1.0 - badSky * 0.94) * (1.0 - clamp(pureFog0, 0.0, 1.0) * 0.95) * mix(0.74, 0.30, polCut);if (u.u_timeMode > 1.5) {' +
    'let vslTrackX = -0.42 + ((u.u_time * 0.0022) % 1.3);let lampPath = exp(-abs(wSpX - vslTrackX + n.x * 0.14) * 24.0) * smoothstep(-0.35, -0.01, dir.y);' +
    'let lampGlint = pow(max(0.0, 0.5 + 0.5 * sin(p.z * 6.5 - u.u_time * 4.2 + n.x * 8.0)), 6.0);sea = sea + vec3<f32>(1.0, 0.86, 0.48) * lampPath * (0.28 + 0.95 * lampGlint) * select(0.55, 1.25, u.u_timeMode > 2.5);}' +
    'if (hlPower > 0.01 && dist < 52.0) {let toSeaHl = p - hlOri;let dSeaHl = length(toSeaHl);let lSeaHl = -toSeaHl / max(dSeaHl, 0.001);' +
    'let coneSeaHl = smoothstep(0.972, 0.996, dot(-lSeaHl, hlAim)) * 1.85 + smoothstep(0.89, 0.975, dot(-lSeaHl, hlAim)) * 0.24;' +
    'sea = sea + hlCol * ((sssCol * 0.55 + vec3<f32>(0.04, 0.14, 0.18)) * max(dot(n, lSeaHl), 0.15) + vec3<f32>(ggxSeaSpec(n, -dir, lSeaHl, distRough, 0.028) * 2.4)) * coneSeaHl / (1.0 + 0.036 * dSeaHl * dSeaHl);}' +
    'let warpUv = p.xz + texN1.rg * 2.2 + texN2.gb * 1.2;let fbmFoamA = fbm(vec2<f32>(warpUv.x * 0.85 - u.u_time * 0.14, warpUv.y * 1.15 + u.u_time * 0.32));' +
    'let fbmFoamB = fbm(OCT_ROT * warpUv * 1.95 - vec2<f32>(u.u_time * 0.22, -u.u_time * 0.28));let vorBubble1 = voronoiRockBlock(warpUv * 1.85 - vec2<f32>(u.u_time * 0.16, u.u_time * 0.30));var vorBubble2 = vec3<f32>(0.0, 1.0, 0.0);' +
    'if (!LITE4 || dist < 34.0) {vorBubble2 = voronoiRockBlock(OCT_ROT * warpUv * 3.65 + vec2<f32>(u.u_time * 0.20, -u.u_time * 0.36));}let webCell1 = smoothstep(0.24, 0.03, vorBubble1.y) * smoothstep(0.32, 0.72, fbmFoamA);' +
    'let webCell2 = smoothstep(0.28, 0.04, vorBubble2.y) * smoothstep(0.34, 0.75, fbmFoamB);let smoothLaceWeb = clamp(webCell1 * 0.80 + webCell2 * 0.50, 0.0, 1.0);' +
    'let shallowBand = smoothstep(1.15, 0.04, bedDepthC) * smoothstep(-2.4, -0.35, combinedBedY);let shoreContact = smoothstep(0.32, 0.02, bedDepthC) * smoothstep(0.28, 0.68, fbmFoamA);' +
    'let sarashiPlume = smoothstep(24.0, 16.0, p.z) * smoothstep(0.48, 0.82, fbmFoamA) * smoothstep(0.32, 0.85, effAmpSea);' +
    'let emeraldPlumeMask = clamp(max(shallowBand * 0.85, sarashiPlume * 0.65) * (0.55 + 0.45 * fbmFoamB), 0.0, 0.72);' +
    'let shoreFoamWeb = clamp((shoreContact * 0.88 + shallowBand * smoothLaceWeb * 0.72 + sarashiPlume * smoothLaceWeb * 0.65), 0.0, 0.95);' +
    'let spindriftGate = smoothstep(0.40, 0.92, windNormSea) * smoothstep(effAmpSea * 0.22 - 0.16, effAmpSea * 0.78 - 0.14, waveH);' +
    'let spindriftStreak = ridgedFbm(vec2<f32>(p.x * 0.65 - u.u_time * rawWindSea * 0.45, p.z * 4.8 + texN1.g * 2.0));let spindrift = spindriftGate * smoothstep(0.46, 0.86, spindriftStreak) * 0.68;' +
    'let shiomeQ = (p.z - 31.0 + sin(p.x * 0.08 + u.u_time * 0.08) * 3.5) / 2.2;let shiomeBand = exp(-(shiomeQ * shiomeQ));let shiomeFoam = shiomeBand * smoothstep(0.42, 0.84, fbmFoamB) * smoothLaceWeb * 0.56;' +
    'let whitecap = smoothstep(effAmpSea * 0.54 - 0.12, effAmpSea * 0.94 - 0.10, waveH) * smoothstep(0.08, 0.65, -n.z + windNormSea * 0.18) * smoothLaceWeb * smoothstep(0.28, 0.95, effAmpSea);' +
    'let totalFoam = clamp(max(max(max(whitecap * 0.92, shoreFoamWeb), spindrift), shiomeFoam), 0.0, 0.96);let bubUv = OCT_ROT * p.xz * 14.0 + texN1.rb * 4.5;' +
    'let microBubble = smoothstep(0.32, 0.86, noise(bubUv) * 0.55 + noise(OCT_ROT * bubUv * 2.1) * 0.45);let foamBumpX = (noise(bubUv + vec2<f32>(0.08, 0.0)) - noise(bubUv - vec2<f32>(0.08, 0.0))) * 1.45;' +
    'let foamBumpZ = (noise(bubUv + vec2<f32>(0.0, 0.08)) - noise(bubUv - vec2<f32>(0.0, 0.08))) * 1.45;let foamN = normalize(vec3<f32>(n.x * 0.45 + foamBumpX * totalFoam, 1.0, n.z * 0.45 + foamBumpZ * totalFoam));' +
    'let foamBase = select(vec3<f32>(0.97, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5);' +
    'foamCol = foamBase * (0.78 + 0.24 * max(dot(foamN, sunDir), 0.0) * (1.0 - badSky * 0.6)) * (0.82 + 0.24 * microBubble);' +
    'let emeraldWaterCol = select(vec3<f32>(0.008, 0.095, 0.165) + sssCol * 0.42, vec3<f32>(0.003, 0.024, 0.048) * nightMoonMul, u.u_timeMode > 2.5);sea = mix(sea, emeraldWaterCol, emeraldPlumeMask * 0.32);' +
    'foamMask = smoothstep(0.24, 0.68, totalFoam);sea = mix(sea, foamCol, foamMask);if (dist < 52.0) {let kelpStream = shiomeBand * smoothstep(0.54, 0.86, fbm(vec2<f32>(p.x * 0.85 - u.u_time * 0.22, p.z * 1.45 + texN1.g * 1.6)));' +
    'let kelpCol4 = select(vec3<f32>(0.11, 0.08, 0.025), vec3<f32>(0.02, 0.02, 0.01) * nightMoonMul, u.u_timeMode > 2.5);sea = mix(sea, kelpCol4 * (0.65 + 0.55 * max(dot(n, sunDir), 0.0)), clamp(kelpStream * 0.88, 0.0, 0.88));' +
    'let riseUv4 = p.xz * 0.24;let riseId4 = floor(riseUv4);let riseRnd4 = hash21(riseId4 + vec2<f32>(4.1, 8.3));if (riseRnd4 > 0.78 && windNormSea < 0.65) {let rAge4 = fract(u.u_time * 0.32 + riseRnd4 * 17.0);' +
    'let rOff4 = (vec2<f32>(hash21(riseId4 + 1.9), hash21(riseId4 + 6.2)) - 0.5) * 0.5;let rD4 = length(fract(riseUv4) - 0.5 - rOff4);' +
    'let rRing4 = cos((rD4 - rAge4 * 0.42) * 72.0) * smoothstep(0.05, 0.0, abs(rD4 - rAge4 * 0.42)) * smoothstep(0.0, 0.12, rAge4) * (1.0 - rAge4);' +
    'sea = sea + (refl * 0.35 + sunCol * 0.12 * (1.0 - badSky)) * max(0.0, rRing4) * exp(-dist * 0.035);}}' +
    'let saltAerosol = clamp(0.10 + windNormSea * 0.46 + effAmpSea * 0.14, 0.0, 0.85) * (1.0 - exp(-dist * 0.0020)) * exp(-max(0.0, p.y) * 0.35);' +
    'let mieHazeSea = pow(max(dot(dir, sunDir), 0.0), 5.0) * (1.0 - badSky * 0.85) * (1.0 - exp(-dist * 0.0018));sea = mix(sea, horSky * 0.92 + sunCol * mieHazeSea * 0.18, clamp(saltAerosol * 0.48, 0.0, 0.58));' +
    'let rainMistSea = clamp(u.u_weatherA.y * 0.48, 0.0, 0.85) * (1.0 - exp(-dist * 0.012)) * (0.72 + 0.28 * fbm(p.xz * 0.06 - vec2<f32>(u.u_time * 0.3, 0.0)));' +
    'sea = mix(sea, mix(horSky * 0.78, vec3<f32>(0.55, 0.64, 0.72), 0.45), rainMistSea * 0.48);if (abs(seaCond0 - 2.0) < 0.2) {' +
    'sea = mix(sea, vec3<f32>(0.16, 0.22, 0.11) * select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5), 0.58 * exp(-dist * 0.006));}else if (abs(seaCond0 - 3.0) < 0.2) {' +
    'let rtBand = smoothstep(0.38, 0.82, fbm(p.xz * 0.08 + vec2<f32>(u.u_time * 0.04, 0.0)));sea = mix(sea, vec3<f32>(0.36, 0.10, 0.06) * select(1.0, 0.15, u.u_timeMode > 2.5), rtBand * 0.62 * exp(-dist * 0.005));' +
    'if (u.u_timeMode > 1.5) {sea = sea + vec3<f32>(0.08, 0.52, 1.0) * clamp(totalFoam * 1.4 + rtBand * 0.28, 0.0, 1.0) * 1.45 * exp(-dist * 0.015);}}else if (abs(seaCond0 - 4.0) < 0.2) {' +
    'let kearashi = smoothstep(0.28, 0.82, fbm(p.xz * 0.18 - vec2<f32>(u.u_time * 0.22, u.u_time * 0.14))) * exp(-dist * 0.012);sea = mix(sea, horSky * 0.92 + vec3<f32>(0.18), kearashi * 0.56);}' +
    'let fogAmtSea = clamp(pureFog0 + u.u_weatherA.y * 0.16, 0.0, 1.0);let seaFogDensity = 0.00055 + pow(max(0.0, fogAmtSea), 1.35) * 0.034;' +
    'let horizonBlend = clamp(exp(-dist * seaFogDensity) * smoothstep(1550.0, 960.0, dist), 0.0, 1.0);let seaFogCol = select(vec3<f32>(0.68, 0.73, 0.78), vec3<f32>(0.032, 0.044, 0.064), u.u_timeMode > 2.5);' +
    'let farSeaCol = mix(mix(horSky * 0.88, horSky * 0.84 + sssCol * 0.15, 0.22 * (1.0 - badSky)), seaFogCol, clamp(fogAmtSea * 1.15, 0.0, 1.0));col = mix(farSeaCol, sea, horizonBlend);}' +
    'if (hitReefRock && tReefRock <= waterHitDist + 0.15) {let hp = ori + dir * tReefRock;let geomN = landN.xyz;var rn = geomN;let distFadeR = exp(-tReefRock * 0.042);let wTri = abs(geomN);' +
    'let triW = wTri / max(1e-4, wTri.x + wTri.y + wTri.z);let uvXZ = hp.xz;let uvXY = vec2<f32>(hp.x * 0.85 + hp.z * 0.35, hp.y);let uvZY = vec2<f32>(hp.z * 0.85 - hp.x * 0.35, hp.y);' +
    'let macroR = fbm(uvXZ * 0.85) * triW.y + fbm(uvXY * 0.85 + vec2<f32>(3.1, 7.4)) * triW.z + fbm(uvZY * 0.85 + vec2<f32>(8.3, 1.9)) * triW.x;let strataR = ridgedFbm(vec2<f32>(hp.x * 1.65 - hp.z * 0.85 + macroR * 1.4, hp.y * 2.8));' +
    'let cragR = ridgedFbm(uvXZ * 4.6) * triW.y + ridgedFbm(uvXY * 4.6) * triW.z + ridgedFbm(uvZY * 4.6) * triW.x;let coarseGritR = (noise(uvXZ * 72.0) * triW.y + noise(uvXY * 72.0) * triW.z + noise(uvZY * 72.0) * triW.x) - 0.5;' +
    'let fineSandR = (noise(uvXZ * 210.0) * triW.y + noise(uvXY * 210.0) * triW.z + noise(uvZY * 210.0) * triW.x) - 0.5;' +
    'let microGritR = ((noise(uvXZ * 480.0) * triW.y + noise(uvXY * 480.0) * triW.z + noise(uvZY * 480.0) * triW.x) - 0.5) * distFadeR;let eGritR = 0.0045;' +
    'let gXR = (noise((uvXZ + vec2<f32>(eGritR, 0.0)) * 210.0) * triW.y + noise((uvXY + vec2<f32>(eGritR * 0.85, 0.0)) * 210.0) * triW.z + noise((uvZY - vec2<f32>(eGritR * 0.35, 0.0)) * 210.0) * triW.x) - 0.5;' +
    'let gYR = (noise(uvXZ * 210.0) * triW.y + noise((uvXY + vec2<f32>(0.0, eGritR)) * 210.0) * triW.z + noise((uvZY + vec2<f32>(0.0, eGritR)) * 210.0) * triW.x) - 0.5;' +
    'let gZR = (noise((uvXZ + vec2<f32>(0.0, eGritR)) * 210.0) * triW.y + noise((uvXY + vec2<f32>(eGritR * 0.35, 0.0)) * 210.0) * triW.z + noise((uvZY + vec2<f32>(eGritR * 0.85, 0.0)) * 210.0) * triW.x) - 0.5;' +
    'let gritGradR = vec3<f32>(gXR - fineSandR, gYR - fineSandR, gZR - fineSandR) * 1.8 + vec3<f32>(microGritR * 0.65, microGritR * 0.50, -microGritR * 0.65);' +
    'let pitHoleR = smoothstep(0.36, 0.48, abs(coarseGritR)) * (0.32 + 0.40 * cragR) * distFadeR;let shdR = landShd;' +
    'let microCreviceR = pow(max(0.0, 1.0 - abs(noise(hp.xz * 13.5 + vec2<f32>(cragR * 2.0, hp.y * 5.0)) * 2.0 - 1.0)), 5.5);let aoR = clamp((1.0 - microCreviceR * 0.48) * (0.76 + 0.24 * cragR), 0.26, 1.0);' +
    'let windNormR = clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0);let effAmpR = max(u.u_waveAmp, pow(max(0.0, windNormR), 1.65) * 1.45);let localSeaR = -mapLow(vec3<f32>(hp.x, 0.0, hp.z), u.u_time, effAmpR);' +
    'let swashR = 0.5 + 0.5 * (sin(u.u_time * 1.35 + hp.x * 0.36 - hp.z * 0.44 + macroR * 2.0) * 0.68 + sin(u.u_time * 2.05 - hp.x * 0.24 + hp.z * 0.65) * 0.32);let poreWickR = (macroR - 0.5) * 0.14 + coarseGritR * 0.08 + cragR * 0.06;' +
    'let permReachR = 0.26 + effAmpR * 0.17 + (macroR - 0.5) * 0.18;let permWetR = smoothstep(permReachR + 0.24, permReachR - 0.10, hp.y);let wetReachR = max(permReachR + 0.04, localSeaR + swashR * (0.08 + effAmpR * 0.28) + poreWickR);' +
    'var splashWetR = max(smoothstep(wetReachR + 0.09, wetReachR - 0.03, hp.y), smoothstep(0.10, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * 0.45);var wetBandR = max(permWetR, splashWetR);' +
    'let capillaryRimR = smoothstep(0.045, 0.0, abs(hp.y - (wetReachR + 0.015))) * (1.0 - permWetR) * (0.45 + 0.35 * cragR);let barnacleCell = (uvXZ + vec2<f32>(hp.y * 0.65, -hp.y * 0.55)) * 62.0;let bRnd = hash21(floor(barnacleCell));' +
    'let barnacleMask = smoothstep(0.22, 0.04, abs(hp.y - (permReachR - 0.05))) * step(0.54, fineSandR + 0.5) * distFadeR;' +
    'let greenMossMask = smoothstep(2.0, 3.8, hp.y) * smoothstep(0.22, 0.68, geomN.y + (macroR - 0.5) * 0.38) * smoothstep(0.32, 0.76, cragR);' +
    'let noriMask = smoothstep(0.28, 0.04, abs(hp.y - (permReachR - 0.24))) * smoothstep(0.38, 0.76, cragR);' +
    'rn = normalize(rn + (gritGradR + vec3<f32>((strataR - 0.5) * 0.24 + (cragR - 0.5) * 0.22 + coarseGritR * 0.18, 0.0, (cragR - 0.5) * 0.22 + fineSandR * 0.16)) * distFadeR);' +
    'let lScaleR = select(1.0, 0.34 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.38);let cliffStoneR = mix(vec3<f32>(0.20, 0.18, 0.16), vec3<f32>(0.54, 0.48, 0.40), strataR * 0.55 + cragR * 0.45);' +
    'let benchStoneR = mix(vec3<f32>(0.56, 0.50, 0.41), vec3<f32>(0.78, 0.72, 0.60), macroR * 0.50 + (coarseGritR + 0.5) * 0.50);var rockCol = mix(cliffStoneR, benchStoneR, smoothstep(0.28, 0.80, clamp(rn.y, 0.0, 1.0)));' +
    'rockCol = rockCol * (0.82 + 0.36 * (coarseGritR + 0.5));let scrubColR = select(select(vec3<f32>(0.06, 0.20, 0.06), vec3<f32>(0.28, 0.21, 0.07), isAutumnS), vec3<f32>(0.20, 0.17, 0.12), isWinterS);' +
    'rockCol = mix(rockCol, scrubColR, greenMossMask * 0.72);rockCol = mix(rockCol, vec3<f32>(0.84, 0.82, 0.78), barnacleMask * 0.82);rockCol = mix(rockCol, vec3<f32>(0.04, 0.16, 0.06), noriMask * 0.85);if (u.u_weatherB.x > 1.05) {' +
    'let snowR = smoothstep(0.10, 0.52, rn.y + (macroR - 0.44) * 0.38) * smoothstep(wetReachR - 0.15, wetReachR + 0.10, hp.y) * smoothstep(1.05, 1.75, u.u_weatherB.x);wetBandR = wetBandR * (1.0 - snowR * 0.92);' +
    'rockCol = mix(rockCol, mix(vec3<f32>(0.68, 0.78, 0.94), vec3<f32>(0.98, 0.99, 1.0), clamp(0.38 + rn.y * 0.62, 0.0, 1.0)), snowR * 0.96);}let skyFillR = horSky * (0.18 + 0.22 * clamp(rn.y, 0.0, 1.0)) + vec3<f32>(0.12, 0.12, 0.13);' +
    'let seaBounceR = vec3<f32>(0.04, 0.68, 0.64) * (0.22 * smoothstep(1.2, 0.0, hp.y) * (1.0 - clamp(rn.y, 0.0, 1.0) * 0.5));let directSunR = sunCol * pow(max(dot(rn, sunDir), 0.0), 0.85) * 0.88 * shdR;' +
    'let dryLitR = rockCol * (skyFillR + seaBounceR + directSunR) * aoR * lScaleR;' +
    'let wetLitR = (rockCol * vec3<f32>(0.28, 0.30, 0.33)) * (skyFillR + seaBounceR * 1.35 + sunCol * max(dot(rn, sunDir), 0.0) * 1.15 * shdR) * aoR * lScaleR;' +
    'var litRockR = mix(dryLitR, wetLitR, clamp(permWetR * 0.92 + splashWetR * 0.78, 0.0, 0.94));litRockR = litRockR * (1.0 - capillaryRimR * 0.14);let wetFilmR = clamp(permWetR * 0.96 + splashWetR * 0.74 + noriMask * 0.50, 0.0, 1.0);' +
    'let specR = (ggxSpecReef(rn, -dir, sunDir, 0.86, 0.035) * 0.24 + ggxSpecReef(rn, -dir, sunDir, mix(0.18, 0.045, permWetR), 0.022) * wetFilmR * 1.90) * (0.28 + 0.72 * shdR) * (1.0 - badSky * 0.78);' +
    'let wetGrainGlintR = pow(max(dot(reflect(dir, rn), sunDir), 0.0), 180.0) * smoothstep(0.28, 0.48, abs(fineSandR)) * wetFilmR * (1.0 - badSky * 0.85) * 1.45;' +
    'let coatFresR = (0.02 + 0.98 * pow(clamp(1.0 - max(dot(rn, -dir), 0.0), 0.0, 1.0), 5.0)) * (permWetR * 0.62 + splashWetR * 0.34) * lScaleR;var hlRockAdd = vec3<f32>(0.0);if (hlPower > 0.01) {let toHl = hp - hlOri;' +
    'let dHl = length(toHl);let lHl = -toHl / max(dHl, 0.001);let coneHl = smoothstep(0.972, 0.996, dot(-lHl, hlAim)) * 1.85 + smoothstep(0.89, 0.975, dot(-lHl, hlAim)) * 0.24;' +
    'hlRockAdd = hlCol * (rockCol * mix(1.0, 0.48, wetFilmR) * max(dot(rn, lHl), 0.0) + vec3<f32>(ggxSpecReef(rn, -dir, lHl, 0.06, 0.024) * wetFilmR * 2.1)) * coneHl / (1.0 + 0.036 * dHl * dHl);}' +
    'col = litRockR * (1.0 - coatFresR * 0.35) + hlRockAdd + sunCol * (specR + wetGrainGlintR) + getUnifiedSky(reflect(dir, rn), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y) * coatFresR;' +
    'let poolDist = length((hp.xz - vec2<f32>(2.25, 31.6)) * vec2<f32>(0.45, 0.55));if (poolDist < 0.38 && hp.y < 2.65 && hp.y > 2.10) {let poolDepth = 2.65 - hp.y;' +
    'let poolN = normalize(vec3<f32>((noise(hp.xz * 24.0 + u.u_time * 0.4) - 0.5) * 0.025, 1.0, (noise(hp.xz * 24.0 - u.u_time * 0.35) - 0.5) * 0.025));' +
    'let poolFres = clamp(0.04 + 0.96 * pow(1.0 - max(dot(poolN, -dir), 0.0), 4.5), 0.0, 0.95);let poolSky = getUnifiedSky(reflect(dir, poolN), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'let poolWaterCol = mix(col * vec3<f32>(0.35, 0.52, 0.56) * exp(-poolDepth * 1.4), poolSky, poolFres * mix(0.85, 0.25, clamp(u.u_polarized, 0.0, 1.0)));' +
    'col = mix(col, poolWaterCol, smoothstep(0.38, 0.26, poolDist) * smoothstep(0.0, 0.04, poolDepth));}let reefFoamCol = select(vec3<f32>(0.95, 0.98, 1.0), vec3<f32>(0.24, 0.34, 0.46), u.u_timeMode > 2.5);' +
    'let subDepthR = max(0.0, localSeaR - hp.y);if (subDepthR > 0.0) {let optPathR = subDepthR / max(0.22, -dir.y);let caustUvR = hp.xz * 3.4 + vec2<f32>(hp.y * 1.5 + u.u_time * 0.42, -u.u_time * 0.36);' +
    'let cR = pow(clamp((1.0 - abs(noise(caustUvR + vec2<f32>(0.05, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * caustUvR * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);' +
    'let cB = pow(clamp((1.0 - abs(noise(caustUvR - vec2<f32>(0.05, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * caustUvR * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);' +
    'let caustNetR = vec3<f32>(cR, (cR + cB) * 0.5, cB) * sunCol * max(0.18, rn.y * 0.7 + 0.3) * exp(-subDepthR * 0.85) * (1.0 - badSky * 0.85) * 1.30;' +
    'let subBodyR = mix(mix(deepWater, sssCol * 0.72, 0.40) * lScaleR, (col + caustNetR) * exp(-vec3<f32>(2.35, 0.94, 0.58) * optPathR), clamp(exp(-optPathR * 0.85), 0.0, 0.94));' +
    'let waterContactAoR = 1.0 - exp(-subDepthR * 14.0) * 0.28;let meniscusR = smoothstep(0.055, 0.0, abs(subDepthR - 0.012)) * smoothstep(0.24, 0.72, macroR * 0.5 + cragR * 0.5) * 0.84;' +
    'col = mix(col, mix((subBodyR + refl * clamp(fresnel * 0.75, 0.0, 0.82)) * waterContactAoR, reefFoamCol, meniscusR), smoothstep(0.0, 0.016, subDepthR));}if (pureFog0 > 0.05) {let rockFogAmt = clamp(pureFog0, 0.0, 1.0);' +
    'let rockFogT = 1.0 - exp(-tReefRock * pow(max(0.0, rockFogAmt), 1.35) * 0.042);let rockFogCol = select(vec3<f32>(0.68, 0.73, 0.78), vec3<f32>(0.032, 0.044, 0.064), u.u_timeMode > 2.5);' +
    'col = mix(col, rockFogCol, clamp(rockFogT, 0.0, 0.96));}}if (hitCape) {let cp = ori + dir * tCape;var rnC = landN.xyz;let selfShadowC = landShd;let gMacroC = fbm(cp.xz * 0.75);' +
    'let strataValC = ridgedFbm(vec2<f32>(cp.x * 1.5 - cp.z * 0.85 + gMacroC * 1.4, cp.y * 2.4));let cragMedC = ridgedFbm(cp.xz * 4.2 + vec2<f32>(cp.y * 1.8, 1.8));let cragFineC = ridgedFbm(cp.xz * 10.5 - vec2<f32>(2.4, cp.y * 3.2));' +
    'let gritC = noise(cp.xz * 38.0 + vec2<f32>(cp.y * 28.0, 0.0));let poreC = noise(cp.xz * 86.0 - vec2<f32>(0.0, cp.y * 72.0));' +
    'let microCreviceC = pow(max(0.0, 1.0 - abs(noise(cp.xz * 13.5 + vec2<f32>(cragMedC * 2.0, cp.y * 5.0)) * 2.0 - 1.0)), 5.5);' +
    'let bxC = (strataValC - 0.5) * 0.30 + (cragMedC - 0.5) * 0.30 + (cragFineC - 0.5) * 0.22 + (gritC - 0.5) * 0.18;let bzC = (cragMedC - 0.5) * 0.28 + (cragFineC - 0.5) * 0.24 + (poreC - 0.5) * 0.16;' +
    'rnC = normalize(rnC + vec3<f32>(bxC, 0.0, bzC));let lScaleC = select(1.0, 0.34 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.38);let nDotSC = max(dot(rnC, sunDir), 0.0);let upFaceC = clamp(rnC.y, 0.0, 1.0);' +
    'let microAoC = (1.0 - microCreviceC * 0.58) * (0.76 + 0.24 * cragFineC);let cliffStoneC = mix(vec3<f32>(0.20, 0.18, 0.16), vec3<f32>(0.54, 0.48, 0.40), strataValC * 0.55 + cragFineC * 0.45);' +
    'let benchStoneC = mix(vec3<f32>(0.56, 0.50, 0.41), vec3<f32>(0.78, 0.72, 0.60), gMacroC * 0.50 + gritC * 0.50);var rockAlbedoC = mix(cliffStoneC, benchStoneC, smoothstep(0.28, 0.80, upFaceC));' +
    'rockAlbedoC = rockAlbedoC * (0.82 + 0.36 * gritC);var localSeaYCape = -9.0;var prevSeaYCape = -9.0;if (cp.y < 5.6) {let splashSeaPtC = vec3<f32>(min(-1.0, cp.x + 2.4), 0.0, clamp(cp.z - 1.2, 12.0, 92.0));' +
    'localSeaYCape = -mapLow(splashSeaPtC, u.u_time, u.u_waveAmp);prevSeaYCape = -mapLow(splashSeaPtC, u.u_time - 0.22, u.u_waveAmp);}let waveRiseVelC = clamp((localSeaYCape - prevSeaYCape) / max(0.28, u.u_waveAmp * 0.32), -0.8, 1.6);' +
    'let surgeBurstC = smoothstep(-0.10, 0.70, waveRiseVelC);let effW2C = u.u_waveAmp * 0.68;let wetTopC = 0.65 + effW2C * 0.62 + (gMacroC - 0.5) * 0.28;let liveWetTopC = max(wetTopC, localSeaYCape + 0.42);' +
    'var wetnessC = smoothstep(liveWetTopC + 0.36, liveWetTopC - 0.14, cp.y);wetnessC = max(wetnessC, clamp(max(u.u_weatherA.y, u.u_weatherA.w), 0.0, 1.0) * 0.45);var capeSnow = 0.0;{' +
    'let bushClumpC = ridgedFbm(cp.xz * 2.6 + vec2<f32>(cp.y * 1.4, 3.7)) * 0.6 + noise(cp.xz * 14.0 + cp.y * 9.0) * 0.4;' +
    'let cliffScrubC = smoothstep(15.2, 17.8, cp.y) * smoothstep(0.18, 0.62, upFaceC + (gMacroC - 0.5) * 0.40) * smoothstep(0.24, 0.66, cragMedC);' +
    'let deepBushGreen = mix(vec3<f32>(0.012, 0.038, 0.016), vec3<f32>(0.036, 0.088, 0.028), bushClumpC);' +
    'let scrubColC = select(select(deepBushGreen, mix(vec3<f32>(0.10, 0.06, 0.02), vec3<f32>(0.22, 0.13, 0.04), bushClumpC), isAutumnS), mix(vec3<f32>(0.05, 0.06, 0.05), vec3<f32>(0.12, 0.11, 0.09), bushClumpC), isWinterS);' +
    'rockAlbedoC = mix(rockAlbedoC, scrubColC, clamp(cliffScrubC * 0.94, 0.0, 0.95));let barnacleC = smoothstep(0.22, 0.04, abs(cp.y - (wetTopC - 0.05))) * step(0.54, poreC);' +
    'rockAlbedoC = mix(rockAlbedoC, vec3<f32>(0.84, 0.82, 0.78), barnacleC * 0.82);let seaweedC = smoothstep(0.28, 0.04, abs(cp.y - (wetTopC - 0.24))) * smoothstep(0.38, 0.76, cragMedC);' +
    'rockAlbedoC = mix(rockAlbedoC, vec3<f32>(0.04, 0.16, 0.06), seaweedC * 0.85);if (isWinterS && u.u_weatherB.x > 0.95) {let hvySnC = smoothstep(0.95, 1.65, u.u_weatherB.x);let waveWashLimitC = wetTopC + u.u_waveAmp * 0.38;' +
    'let meltEdgeC = smoothstep(waveWashLimitC - 0.12, waveWashLimitC + 0.28, cp.y);capeSnow = smoothstep(0.08, 0.46, upFaceC + (gMacroC - 0.42) * 0.42) * meltEdgeC * hvySnC;' +
    'let slushC = smoothstep(0.04, 0.24, capeSnow) * (1.0 - smoothstep(0.24, 0.55, capeSnow));wetnessC = max(wetnessC * (1.0 - capeSnow * 0.94), slushC * 0.72);' +
    'rnC = normalize(mix(rnC, normalize(vec3<f32>(rnC.x * 0.32, max(0.38, rnC.y), rnC.z * 0.32)), capeSnow * 0.82));' +
    'let cSnowAlbedo = mix(vec3<f32>(0.68, 0.78, 0.94), vec3<f32>(0.98, 0.99, 1.0), clamp(0.38 + rnC.y * 0.62 + (gMacroC - 0.5) * 0.25, 0.0, 1.0));rockAlbedoC = mix(rockAlbedoC, cSnowAlbedo, smoothstep(0.06, 0.45, capeSnow) * 0.98);}}' +
    'let skyFillC = horSky * (0.18 + 0.22 * upFaceC) + vec3<f32>(0.12, 0.12, 0.13);let waterBounceC = vec3<f32>(0.04, 0.68, 0.64) * (0.22 * smoothstep(1.2, 0.0, cp.y) * (1.0 - upFaceC * 0.5));' +
    'let dryRockC = rockAlbedoC * (skyFillC + waterBounceC + sunCol * pow(nDotSC, 0.85) * 0.88 * selfShadowC) * microAoC * lScaleC;' +
    'let wetRockC = (rockAlbedoC * vec3<f32>(0.28, 0.30, 0.33)) * (skyFillC + waterBounceC * 1.35 + sunCol * nDotSC * 1.15 * selfShadowC) * microAoC * lScaleC;' +
    'let fresC = pow(clamp(1.0 - max(dot(rnC, -dir), 0.0), 0.0, 1.0), 3.8) * wetnessC * 0.45;let specC = pow(max(dot(rnC, normalize(sunDir - dir)), 0.0), 54.0) * wetnessC * 2.15 * selfShadowC;' +
    'let cSnowSparkle = smoothstep(0.84, 0.98, poreC) * smoothstep(0.45, 0.85, capeSnow) * (0.35 + 0.65 * nDotSC) * 0.55 * lScaleC;' +
    'var finalRockC = mix(dryRockC, wetRockC, wetnessC * 0.92) + getUnifiedSky(reflect(dir, rnC), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y) * fresC * lScaleC + sunCol * specC + vec3<f32>(0.96, 0.99, 1.0) * cSnowSparkle;' +
    'let stormC = clamp((u.u_waveAmp - 0.65) / 2.8, 0.0, 1.0);let coverDepthC = (localSeaYCape + 0.16) - cp.y;if (coverDepthC > -0.10 && cp.y > -0.45 && u.u_waveAmp > 0.45) {let stormRunGateC = smoothstep(0.45, 1.05, u.u_waveAmp);' +
    'let streamRipC = fbm(vec2<f32>(cp.x * 3.6 + rnC.x * 2.2, cp.z * 2.4 + cp.y * 3.2 + u.u_time * 2.8)) * 0.6 + noise(cp.xz * 22.0) * 0.4;' +
    'let filmNC = normalize(rnC + vec3<f32>((streamRipC - 0.5) * 0.42, 0.25, (streamRipC - 0.5) * 0.42));let filmReflC = getUnifiedSky(reflect(dir, filmNC), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'let filmFresC = (0.06 + 0.42 * pow(1.0 - max(dot(filmNC, -dir), 0.0), 3.6)) * smoothstep(0.08, -0.18, dir.y);let filmSpecC = pow(max(dot(filmNC, normalize(sunDir - dir)), 0.0), 64.0) * 2.2 * (1.0 - badSky * 0.75);' +
    'let filmCoverC = smoothstep(-0.10, 0.14, coverDepthC) * stormRunGateC;finalRockC = mix(finalRockC, finalRockC * 0.56 + filmReflC * filmFresC * 0.72 * lScaleC + horSky * 0.08 * lScaleC + sunCol * filmSpecC, filmCoverC * 0.78);' +
    'let lipBandC = smoothstep(0.16, 0.0, abs(coverDepthC - 0.02));let laceStreaksC = smoothstep(0.28, 0.78, ridgedFbm(vec2<f32>(cp.x * 4.8 + gMacroC * 2.0, cp.y * 4.2 + u.u_time * 3.2)));' +
    'let bubbleMicroC = smoothstep(0.32, 0.82, noise(cp.xz * 42.0 + vec2<f32>(0.0, u.u_time * 2.8)));' +
    'let drainFoamC = clamp((lipBandC * 1.15 + smoothstep(-0.04, 0.35, coverDepthC) * laceStreaksC * 0.88) * (0.55 + 0.45 * bubbleMicroC) * stormRunGateC, 0.0, 0.98);' +
    'finalRockC = mix(finalRockC, foamCol * (0.85 + 0.18 * bubbleMicroC), drainFoamC);}if (hlPower > 0.01) {let cCone = smoothstep(0.88, 0.992, dot(dir, hlAim));let cDiff = pow(max(dot(rnC, -dir), 0.0), 1.25);' +
    'let cSpec = pow(max(dot(reflect(dir, rnC), -dir), 0.0), 28.0) * (0.15 + wetnessC * 1.1);finalRockC = finalRockC + (rockAlbedoC * cDiff * 0.92 + hlCol * cSpec * 0.25) * hlCol * 0.42 * cCone * exp(-max(0.0, tCape - 14.0) * 0.022);}' +
    'let capeFogFactor = clamp(exp(-max(0.0, tCape - 36.0) * (0.002 + pureFog0 * 0.036)), 0.0, 1.0);var capeFinal = mix(horSky * 0.92, finalRockC, capeFogFactor);if (waterHitDist < tCape) {let tInWaterC = tCape - waterHitDist;' +
    'if (tInWaterC < 4.5) {let polSubC = mix(1.0, 0.48, clamp(u.u_polarized, 0.0, 1.0));' +
    'let softSubRockC = mix(finalRockC, vec3<f32>(dot(finalRockC, vec3<f32>(0.33, 0.34, 0.33))) * vec3<f32>(0.55, 0.82, 0.88), clamp(tInWaterC * 0.36, 0.0, 0.78));' +
    'let subCaustPhaseC = (cp.x * 2.6 + cp.z * 2.2 + n.x * 3.5) + u.u_time * 1.4;' +
    'let subCaustRgbC = vec3<f32>(pow(max(0.0, 1.0 - abs(sin(subCaustPhaseC + 0.14))), 4.0), pow(max(0.0, 1.0 - abs(sin(subCaustPhaseC))), 4.0), pow(max(0.0, 1.0 - abs(sin(subCaustPhaseC - 0.14))), 4.0)) * exp(-tInWaterC * 1.35) * (1.0 - badSky * 0.85);' +
    'var subRockLitC = softSubRockC + vec3<f32>(0.06, 0.62, 0.68) * subCaustRgbC * 0.48 * lScaleC;let subAbsorbC = exp(-vec3<f32>(1.65, 0.72, 0.42) * tInWaterC * polSubC);subRockLitC = subRockLitC * subAbsorbC;if (hlPower > 0.01) {' +
    'let hlSpecC = pow(max(dot(reflect(dir, n), -dir), 0.0), 48.0) * 0.85 * exp(-tCape * 0.026);' +
    'subRockLitC = subRockLitC + (vec3<f32>(0.015, 0.24, 0.32) * 0.46 * exp(-tCape * 0.032) + hlCol * hlSpecC * 0.35) * smoothstep(0.88, 0.992, dot(dir, hlAim));}' +
    'let subVisC = clamp(exp(-tInWaterC * 0.95 * polSubC) * (1.0 - foamMask * 0.92) * (1.0 - clamp(fresnel * 0.85, 0.0, 0.92)), 0.0, 0.65);col = mix(col, mix(horSky * 0.92, subRockLitC, capeFogFactor), subVisC);}}else {col = capeFinal;' +
    '}}if (landT <= 0.0) {if (u.u_weatherB.z > 0.25 && abs(dir.y) < 0.028) {let mirW = sin(wSpX * 42.0 + u.u_time * 5.2) * cos(dir.y * 280.0 - u.u_time * 3.8);' +
    'col = mix(col, horSky * 1.05, clamp((0.028 - abs(dir.y)) * 18.0 * (0.5 + 0.5 * mirW) * u.u_weatherB.z, 0.0, 0.48));}}if (landT > 0.0) {solidHitDist = landT;}' +
    'if (!hitReefRock && !hitCape && dir.y > -0.01 && dir.y < 0.22 && u.u_timeMode <= 2.5 && badSky < 0.72 && pureFog0 < 0.65) {for (var bi: i32 = 0;bi < 7;bi = bi + 1) {let fbi = f32(bi);' +
    'let bCycle = fract(u.u_time * (0.018 + fbi * 0.0025) + fbi * 0.19);let bx = -0.95 + bCycle * 2.6 + sin(u.u_time * 0.65 + fbi * 2.1) * 0.10;let by = 0.032 + fbi * 0.014 + sin(u.u_time * 0.95 + fbi * 1.7) * 0.008;' +
    'let dBird = vec2<f32>((wSpX - bx) * 1.25, (dir.y - by) * 2.2);if (length(dBird) < 0.026) {let flap = sin(u.u_time * (6.8 + fbi * 0.55) + fbi * 3.0) * 0.45;let wingSpan = 0.014 - fbi * 0.0009;let wx = abs(dBird.x);' +
    'let wingY = pow(wx / max(0.004, wingSpan), 1.4) * 0.0055 * flap;if (wx < wingSpan && abs(dBird.y - wingY) < 0.0010) {let birdCol = mix(vec3<f32>(0.14, 0.16, 0.20), vec3<f32>(0.94, 0.96, 0.98), smoothstep(0.0, wingSpan * 0.5, wx));' +
    'col = mix(col, birdCol, (1.0 - badSky) * (1.0 - pureFog0) * 0.85);}}}}if (u.u_weatherA.y > 0.05) {let rainAmt = clamp(u.u_weatherA.y, 0.0, 2.0);' +
    'let rCol = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rCol * 0.85, clamp(squallBand * rainAmt * 0.34, 0.0, 0.48));}if (!hitReefRock && !hitCape && dir.y > -0.055 && dir.y < 0.038) {let fLight = select(select(0.0, 0.75, u.u_timeMode > 1.5), 1.0, u.u_timeMode > 2.5);' +
    'let tosenX = wSpX - (-0.36 + ((u.u_time * 0.0055) % 1.4));let fDirY = dir.y - (sin(u.u_time * 1.65 + tosenX * 5.0) * 0.0012 * min(2.2, u.u_waveAmp) - 0.0195);if (tosenX < -0.08 && tosenX > -0.62) {let wakeDist = -tosenX - 0.08;' +
    'let wakeHalf = 0.004 + wakeDist * 0.022;let wakeY = -0.003 - wakeDist * 0.008;let wakeDy = abs(fDirY - wakeY);if (wakeDy < wakeHalf) {let wakeTex = fbm(vec2<f32>(tosenX * 38.0 - u.u_time * 1.4, fDirY * 220.0));' +
    'let wakeEdge = smoothstep(wakeHalf, wakeHalf * 0.15, wakeDy) * smoothstep(0.54, 0.0, wakeDist);let wakeA = wakeEdge * smoothstep(0.26, 0.78, wakeTex) * 0.86;' +
    'col = mix(col, select(vec3<f32>(0.95, 0.98, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5), wakeA * (1.0 - pureFog0 * 0.75));}}if (abs(tosenX) < 0.16 && fDirY > -0.018 && fDirY < 0.042) {' +
    'let fOri = vec3<f32>(tosenX / 0.072, (fDirY - 0.004) / 0.072 + 0.42, -3.5);let rotB = rotX3(0.16 + sin(u.u_time * 1.55) * 0.02) * rotY3(-0.32);var tB = 1.6;var bMat = 1.0;var hitB = false;for (var bi: i32 = 0;bi < 18;' +
    'bi = bi + 1) {let bd = mapTosenBoat3D(rotB * (fOri + vec3<f32>(0.0, -0.09, 1.0) * tB), &bMat);if (bd < 0.010) {hitB = true;break;}tB = tB + max(0.028, bd * 1.02);}if (hitB) {' +
    'let qB = rotB * (fOri + vec3<f32>(0.0, -0.09, 1.0) * tB);if (qB.y > -0.045) {let nB = calcTosenNormal3D(qB);let diffB = 0.36 + 0.74 * max(dot(nB, sunDir), 0.0);' +
    'var albB = select(vec3<f32>(0.94, 0.96, 0.99), vec3<f32>(0.84, 0.14, 0.14), bMat > 1.5 && bMat < 2.5);if (bMat > 2.5 && bMat < 3.5) {albB = vec3<f32>(0.88, 0.16, 0.16);}if (bMat > 3.5 && bMat < 4.5) {' +
    'albB = vec3<f32>(0.82, 0.14, 0.15);}if (bMat > 4.5 && bMat < 5.5) {albB = select(vec3<f32>(0.04, 0.14, 0.24), vec3<f32>(1.0, 0.82, 0.36) * 2.2, fLight > 0.3);}if (bMat > 5.5 && bMat < 6.5) {albB = vec3<f32>(0.08, 0.09, 0.11);}' +
    'if (bMat > 8.5) {albB = select(vec3<f32>(0.90, 0.94, 0.98), vec3<f32>(1.0, 0.96, 0.78) * 2.4, fLight > 0.3);}let isBulbB = ((bMat > 4.5 && bMat < 5.5) || bMat > 8.5) && fLight > 0.3;' +
    'var litB = select(albB * diffB * select(1.0 - badSky * 0.32, 0.20 * nightMoonMul, u.u_timeMode > 2.5), albB, isBulbB);let bowSpray = smoothstep(0.025, 0.0, abs(qB.y + 0.015)) * smoothstep(0.2, 1.85, qB.x);' +
    'litB = mix(litB, vec3<f32>(0.96, 0.99, 1.0), bowSpray * 0.82);col = mix(horSky, litB, 0.92 * (1.0 - pureFog0 * 0.78));}}}let vslX = wSpX - (-0.42 + ((u.u_time * 0.0022) % 1.3));' +
    'if (abs(vslX) < 0.095 && fDirY > -0.010 && fDirY < 0.026) {let vOri = vec3<f32>(vslX / 0.044, (fDirY - 0.0025) / 0.044 + 0.40, -3.5);let rotV = rotX3(0.14) * rotY3(-0.34);var tV = 1.6;var vMat = 1.0;var hitV = false;' +
    'for (var vi: i32 = 0;vi < 16;vi = vi + 1) {let vd = mapSquidVessel3D(rotV * (vOri + vec3<f32>(0.0, -0.09, 1.0) * tV), &vMat);if (vd < 0.012) {hitV = true;break;}tV = tV + max(0.032, vd * 1.04);}if (hitV) {' +
    'let qV = rotV * (vOri + vec3<f32>(0.0, -0.09, 1.0) * tV);if (qV.y > -0.035) {let nV = calcSquidNormal3D(qV);let diffV = 0.38 + 0.72 * max(dot(nV, sunDir), 0.0);' +
    'var albV = select(vec3<f32>(0.92, 0.94, 0.97), vec3<f32>(0.50, 0.08, 0.10), vMat > 1.5 && vMat < 2.5);if (vMat > 2.5 && vMat < 3.5) {albV = vec3<f32>(0.04, 0.42, 0.86);}if (vMat > 4.5 && vMat < 5.5) {' +
    'albV = select(vec3<f32>(0.03, 0.10, 0.18), vec3<f32>(1.0, 0.80, 0.34) * 2.2, fLight > 0.3);}if (vMat > 7.5 && vMat < 8.5) {albV = vec3<f32>(0.90, 0.88, 0.82);}if (vMat > 10.5) {' +
    'albV = select(vec3<f32>(0.88, 0.92, 0.96), vec3<f32>(1.0, 0.90, 0.58) * 3.2, fLight > 0.3);}let isBulbV = (vMat > 10.5 || (vMat > 4.5 && vMat < 5.5)) && fLight > 0.3;' +
    'var litV = select(albV * diffV * select(1.0 - badSky * 0.32, 0.20 * nightMoonMul, u.u_timeMode > 2.5), albV, isBulbV);litV = mix(litV, vec3<f32>(0.95, 0.98, 1.0), smoothstep(0.015, 0.0, abs(qV.y + 0.01)) * 0.65);' +
    'col = mix(horSky, litV, 0.88 * (1.0 - pureFog0 * 0.55));}}if (fLight > 0.05 && fDirY < 0.003 && fDirY > -0.014 && abs(vslX) < 0.085) {let lampSpk = 0.72 + 0.28 * sin(vslX * 220.0 + u.u_time * 8.0);' +
    'col = col + vec3<f32>(1.0, 0.88, 0.54) * exp(-length(vec2<f32>(vslX * 1.1, (fDirY + 0.003) * 4.2)) * 22.0) * lampSpk * 1.05 * fLight;}}}' +
    'let sunGlare = pow(max(dot(dir, sunDir), 0.0), 6.0) * (1.0 - badSky * 0.85) * select(0.08, 0.16, u.u_timeMode > 0.5 && u.u_timeMode < 2.5);col = max(col + sunCol * sunGlare, vec3<f32>(0.0));return vec4<f32>(col, solidHitDist);}' +
    'struct LandOut {@location(0) t: vec4<f32>, @location(1) n: vec4<f32>, @location(2) l: vec4<f32> };@fragment fn fs_land(in: VsOut) -> LandOut {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;' +
    'sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));let isSummerS = (abs(u.u_season - 1.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);let isWinterS = (abs(u.u_season - 3.0) < 0.2);' +
    'let seasonSunY = select(select(select(0.30, 0.25, isAutumnS), 0.21, isWinterS), 0.36, isSummerS);let seasonSunX = select(select(0.32, 0.28, isSummerS), 0.36, isWinterS);' +
    'var sunDir = normalize(vec3<f32>(seasonSunX, seasonSunY, 0.90));if (u.u_timeMode > 2.5) {sunDir = normalize(vec3<f32>(-0.22, 0.26, 0.94));}else if (u.u_timeMode > 1.5) {sunDir = normalize(vec3<f32>(-0.30, 0.13, 0.94));}' +
    'else if (u.u_timeMode > 0.5) {sunDir = normalize(vec3<f32>(0.28, 0.15, 0.95));}let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;let fovScale = u.u_camPosFov.w;' +
    'let spEye = sp * (1.0 - 0.042 * dot(sp, sp));let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);let syPan = sin(camPanYaw);' +
    'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let r = resolveLand(ori, dir, sunDir);var o: LandOut;' +
    'o.t = vec4<f32>(select(0.0, r.t, r.kind > 0.5), 0.0, 0.0, 0.0);o.n = vec4<f32>(r.n, r.kind);o.l = vec4<f32>(r.shd, 0.0, 0.0, 1.0);return o;}@fragment fn fs_reefH(in: VsOut) -> @location(0) vec4<f32> {' +
    'return vec4<f32>(getReefIsoSurfaceYCore(vec2<f32>(-16.0, 12.0) + floor(in.pos.xy) * 0.02, false), 0.0, 0.0, 0.0);}@fragment fn fs_capeH(in: VsOut) -> @location(0) vec4<f32> {' +
    'return vec4<f32>(getCapeGroundY(vec2<f32>(-135.0, 14.0) + floor(in.pos.xy) * 0.1), 0.0, 0.0, 0.0);}';

  /* ==========================================================================
   * 4-G. SPOT 6（黄金バナナ湖）専用 Stage ① 背景＆水面 (fs_main)
   *      原本 SPOT6_bay06.txt の足場・小屋・桟橋・小舟・バナナ岩・湖・山・空を同じ式で再現。
   *      動かない物と映り込みと空は bayGeo が保存した絵を読み、水と小舟だけを毎回計算する。
   * ========================================================================== */
  var SPOT6_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 6.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;@group(0) @binding(3) var u_bakeTex: texture_2d<f32>;' +
    '@group(0) @binding(4) var u_linSamp: sampler;@group(1) @binding(0) var u_ridge: texture_2d<f32>;@group(1) @binding(1) var u_sky: texture_2d<f32>;@group(2) @binding(0) var u_bayC: texture_2d<f32>;' +
    '@group(2) @binding(1) var u_bayT: texture_2d<f32>;@group(2) @binding(2) var u_bayA: texture_2d<f32>;@group(2) @binding(3) var u_mirC: texture_2d<f32>;@group(2) @binding(4) var u_mirT: texture_2d<f32>;const LITE6: bool = false;' +
    'struct VsOut {@builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
    'var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));let p = pts[vid];var out: VsOut;out.pos = vec4<f32>(p, 0.0, 1.0);' +
    'out.v_uv = p * 0.5 + 0.5;return out;}const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);fn hash21(p: vec2<f32>) -> f32 {return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);}fn noise(p: vec2<f32>) -> f32 {' +
    'return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).r;}fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;let p2 = OCT_ROT * p;' +
    'let p3 = OCT_ROT * p2;return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.00048828125, 0.0).rg;' +
    'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0);let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0);let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
    'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 {let q = abs(p) - b;return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);}' +
    'fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {return sdBox3(p, b) - r;}fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 {let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);' +
    'return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));}fn sdTireZ3(p: vec3<f32>, R: f32, r: f32) -> f32 {return length(vec2<f32>(length(p.xy) - R, p.z)) - r;}' +
    'fn sdCapsule3(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {let pa = p - a;let ba = b - a;let h = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);return length(pa - ba * h) - mix(r1, r2, h);}' +
    'fn ggxSeaSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0);let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001);' +
    'let vDotH = max(dot(v, h), 0.0);let a = rough * rough;let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;let dTerm = a2 / (3.14159265 * denom * denom + 1e-6);let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
    'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));return (dTerm * gTerm * (f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0))) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;}struct Lit6 {' +
    'dir: vec3<f32>, col: vec3<f32>, moonMul: f32, moonB: f32, bad: f32, fog: f32 };fn light6() -> Lit6 {var o: Lit6;o.fog = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);' +
    'o.bad = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + o.fog * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);let isSummerS = (abs(u.u_season - 1.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);' +
    'let isWinterS = (abs(u.u_season - 3.0) < 0.2);let seasonSunY = select(select(select(0.32, 0.26, isAutumnS), 0.22, isWinterS), 0.36, isSummerS);o.dir = normalize(vec3<f32>(0.34, seasonSunY, 0.88));' +
    'o.col = vec3<f32>(3.85, 3.25, 2.35) * select(1.05, 1.24, isSummerS);let moonIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);o.moonB = select(0.0, pow(max(1e-5, moonIllum), 2.1), moonIllum > 1e-4);' +
    'o.moonMul = select(1.0, 0.14 + 0.65 * o.moonB, u.u_timeMode > 2.5);if (u.u_timeMode > 2.5) {o.dir = normalize(vec3<f32>(-0.22, 0.28, 0.93));o.col = vec3<f32>(0.68, 0.78, 0.96) * (0.08 + 0.72 * o.moonB);}' +
    'else if (u.u_timeMode > 1.5) {o.dir = normalize(vec3<f32>(-0.30, 0.14, 0.94));o.col = vec3<f32>(3.45, 1.62, 0.56);}else if (u.u_timeMode > 0.5) {o.dir = normalize(vec3<f32>(0.28, 0.16, 0.94));o.col = vec3<f32>(3.10, 2.32, 1.48);}' +
    'return o;}fn eyeOf(sp: vec2<f32>) -> vec2<f32> {return sp * (1.0 - 0.036 * dot(sp, sp));}fn dirOf(e: vec2<f32>) -> vec3<f32> {let raw = normalize(vec3<f32>(e.x * u.u_camPosFov.w, e.y * u.u_camPosFov.w + u.u_camAim.y, 1.0));' +
    'let cy = cos(u.u_camAim.x);let sy = sin(u.u_camAim.x);return vec3<f32>(raw.x * cy + raw.z * sy, raw.y, -raw.x * sy + raw.z * cy);}fn eyeTo(r: vec3<f32>) -> vec2<f32> {let cy = cos(u.u_camAim.x);let sy = sin(u.u_camAim.x);' +
    'let vz = max(0.05, r.x * sy + r.z * cy);return vec2<f32>((r.x * cy - r.z * sy) / vz, r.y / vz - u.u_camAim.y) / u.u_camPosFov.w;}struct Pal6 {zenith: vec3<f32>, horizon: vec3<f32>, sun: vec3<f32>, moon: f32 };fn pal6() -> Pal6 {' +
    'let timeMode = u.u_timeMode;let isSnowW = (u.u_weatherB.x > 0.5);var zenith = vec3<f32>(0.018, 0.115, 0.445);var horizon = vec3<f32>(0.48, 0.75, 0.95);var sunCol = vec3<f32>(1.10, 0.98, 0.82);' +
    'let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonNightLum = select(0.0, pow(max(1e-5, moonNightIllum), 2.1), moonNightIllum > 1e-4);if (timeMode > 2.5) {' +
    'let skyMoonK = mix(0.12, 0.72, moonNightLum);zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);' +
    'sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);}else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32);horizon = vec3<f32>(1.12, 0.44, 0.12);sunCol = vec3<f32>(1.15, 0.54, 0.18);}' +
    'else if (timeMode > 0.5) {zenith = vec3<f32>(0.075, 0.245, 0.62);horizon = vec3<f32>(1.08, 0.66, 0.36);sunCol = vec3<f32>(1.10, 0.80, 0.52);}if (isSnowW && timeMode < 2.5) {zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75);' +
    'horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80);}return Pal6(zenith, horizon, sunCol, moonNightLum);}fn skyBase(e: vec3<f32>, sunDir: vec3<f32>, badSky: f32, q: Pal6) -> vec3<f32> {let y = max(e.y, 0.0);' +
    'let timeMode = u.u_timeMode;let zenith = q.zenith;let horizon = q.horizon;let sunCol = q.sun;let optRay = 1.0 - exp(-y * 4.8);var midSky = mix(horizon, zenith, 0.46);if (timeMode > 0.5 && timeMode <= 2.5) {' +
    'let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));}' +
    'var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0);let mieForward = pow(sDot, 5.0) * 0.16 + pow(sDot, 22.0) * 0.14;' +
    'sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), exp(-y * 22.0) * (1.0 - badSky * 0.55) * 0.18);return sky;}fn skyDisc(e: vec3<f32>, sunDir: vec3<f32>, badSky: f32, q: Pal6) -> vec3<f32> {' +
    'let timeMode = u.u_timeMode;let time = u.u_time;let sunCol = q.sun;let moonNightLum = q.moon;let sDot = max(dot(e, sunDir), 0.0);let mieForward = pow(sDot, 5.0) * 0.16 + pow(sDot, 22.0) * 0.14;var sky = vec3<f32>(0.0);' +
    'if (timeMode <= 2.5) {let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);let sunCorona = (pow(sDot, 16.0) * 0.14 + pow(sDot, 140.0) * 0.55 + pow(sDot, 900.0) * 2.2) * (1.0 - badSky * 0.92);' +
    'sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);}else {let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
    'let moonHalo = (pow(sDot, 18.0) * 0.045 + pow(sDot, 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0;' +
    'let cell1 = floor(starGrid1);let rnd1 = hash21(cell1);let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;' +
    'let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7;let cell2 = floor(starGrid2);let rnd2 = hash21(cell2);' +
    'let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);' +
    'let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, fract(rnd1 * 37.3 + rnd2 * 19.1)));let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);' +
    'sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * (0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2)) * starElev;}return sky;}' +
    'fn skyTail(skyIn: vec4<f32>, e: vec3<f32>, sunDir: vec3<f32>, badSky: f32, fogIn: f32, sunCol: vec3<f32>) -> vec4<f32> {let y = max(e.y, 0.0);let timeMode = u.u_timeMode;let time = u.u_time;let windX = u.u_weatherB.y;' +
    'let isSnowW = (u.u_weatherB.x > 0.5);let sDot = max(dot(e, sunDir), 0.0);var sky = skyIn.rgb;var thru = skyIn.a;var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) {' +
    'overcastBase = vec3<f32>(0.025, 0.04, 0.07);}sky = mix(sky, overcastBase, badSky * 0.78);thru = thru * (1.0 - badSky * 0.78);if (fogIn > 0.05) {let fogAmt = clamp(fogIn, 0.0, 1.0);' +
    'let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));' +
    'let sunGlowFog = (pow(sDot, 4.0) * 0.18 + pow(sDot, 16.0) * 0.14) * (1.0 - fogAmt * 0.45);var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;if (timeMode > 1.5 && timeMode <= 2.5) {' +
    'fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;}else if (timeMode > 2.5) {fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4;}let fk = clamp(fogWall * fogAmt * 0.96, 0.0, 0.98);' +
    'sky = mix(sky, fogSkyCol, fk);thru = thru * (1.0 - fk);}return vec4<f32>(sky, thru);}fn skyLow(e: vec3<f32>, L: Lit6, q: Pal6) -> vec3<f32> {let b = skyBase(e, L.dir, L.bad, q) + skyDisc(e, L.dir, L.bad, q);' +
    'return skyTail(vec4<f32>(b, 1.0), e, L.dir, L.bad, L.fog, q.sun).rgb;}fn skyFull(e: vec3<f32>, L: Lit6, q: Pal6) -> vec4<f32> {let y = max(e.y, 0.0);let timeMode = u.u_timeMode;let time = u.u_time;let windX = u.u_weatherB.y;' +
    'let sunDir = L.dir;let badSky = L.bad;let horizon = q.horizon;let sunCol = q.sun;let moonNightLum = q.moon;let sDot = max(dot(e, sunDir), 0.0);var sky = skyBase(e, sunDir, badSky, q);var thru = 1.0;if (timeMode > 2.5) {' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);}if (e.y > 0.012) {' +
    'let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'sky = mix(sky, select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5), cirrusWisp * 0.26);thru = thru * (1.0 - cirrusWisp * 0.26);' +
    'let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;let clDensity = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;' +
    'let sunStepUv = cUv + sunDir.xz * 0.045;let clTrans = exp(-max(0.0, (fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32) - clDensity + 0.18) * 4.2);' +
    'let silverLining = (pow(sDot, 5.0) * 0.42 + pow(sDot, 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);' +
    'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
    'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));if (timeMode > 2.5) {clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum;' +
    'clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum;}var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.14, 0.0, 1.0));if (badSky > 0.1) {clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92);}' +
    'sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));thru = thru * (1.0 - clMask * mix(0.80, 0.98, badSky));if (timeMode <= 2.5 && sDot > 0.35 && badSky < 0.82) {var shaftAcc = 0.0;' +
    'for (var gi: i32 = 1;gi <= 6;gi = gi + 1) {let gt = f32(gi) / 6.0;let gUv = mix(cUv, cUv + sunDir.xz * 0.14, gt);let gDen = fbm(gUv * 2.2) * 0.68 + ridgedFbm(gUv * 3.9) * 0.32;' +
    'shaftAcc = shaftAcc + (1.0 - smoothstep(0.42, 0.72, gDen)) * (1.0 - gt * 0.5);}let shaftBeam = (shaftAcc / 6.0) * pow(sDot, 4.5) * smoothstep(0.32, 0.02, e.y) * (1.0 - clMask * 0.65) * (1.0 - badSky);' +
    'sky = sky + sunCol * shaftBeam * select(0.16, 0.30, timeMode > 0.5);}}return skyTail(vec4<f32>(sky, thru), e, sunDir, badSky, L.fog, sunCol);}fn skyAt(e: vec3<f32>, L: Lit6, q: Pal6) -> vec3<f32> {' +
    'let az = atan2(e.x, select(e.z, 1e-5, abs(e.z) < 1e-5));let s = textureSampleLevel(u_sky, u_linSamp, clamp(vec2<f32>(az / 3.5 + 0.5, sqrt(max(0.0, e.y))), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0);' +
    'return s.rgb + skyDisc(e, L.dir, L.bad, q) * s.a;}' +
    'fn evalMountainHorizon(rd: vec3<f32>, baseCol: vec3<f32>, horSky: vec3<f32>, sunDir: vec3<f32>, sunCol: vec3<f32>, badSky: f32, nightMoonMul: f32, fogIn: f32, aa: f32) -> vec3<f32> {if (rd.y < -0.008 || rd.y >= 0.30) {' +
    'return baseCol;}let aspW = u.u_res.x / max(u.u_res.y, 1.0);let wx = (rd.x / max(0.28, rd.z)) * (aspW / 0.70);let isSpringS = (abs(u.u_season - 0.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);' +
    'let isWinterS = (abs(u.u_season - 3.0) < 0.2);var res = baseCol;let hh = textureSampleLevel(u_ridge, u_linSamp, vec2<f32>(clamp(wx / 24.0 + 0.5, 0.0005, 0.9995), 0.5), 0.0).rg;let farH = hh.x;if (rd.y < farH + aa) {' +
    'let elF = clamp(rd.y / max(0.04, farH), 0.0, 1.0);var fCol = mix(vec3<f32>(0.11, 0.20, 0.30), vec3<f32>(0.34, 0.44, 0.58), elF);if (isWinterS || u.u_weatherB.x > 0.5) {' +
    'fCol = mix(fCol, vec3<f32>(0.92, 0.96, 1.0), smoothstep(0.45, 0.85, elF) * 0.85);}if (u.u_timeMode > 2.5) {fCol = fCol * 0.20 * nightMoonMul;}' +
    'res = mix(res, mix(horSky * 0.94, fCol, clamp(0.48 - badSky * 0.22 - fogIn * 0.35, 0.08, 0.62)), clamp((farH - rd.y) / aa * 0.5 + 0.5, 0.0, 1.0));}let nearH = hh.y;if (rd.y < nearH + aa) {' +
    'let elN = clamp(rd.y / max(0.03, nearH), 0.0, 1.0);let slopeShade = 0.72 + 0.35 * smoothstep(0.25, 0.82, fbm(vec2<f32>(wx * 6.5, rd.y * 28.0)));' +
    'var nCol = mix(vec3<f32>(0.045, 0.135, 0.095), vec3<f32>(0.13, 0.25, 0.16), elN) * slopeShade;if (isSpringS) {nCol = mix(nCol, vec3<f32>(0.88, 0.64, 0.74), smoothstep(0.58, 0.88, fbm(vec2<f32>(wx * 7.5, rd.y * 26.0))) * 0.42);}' +
    'else if (isAutumnS) {nCol = mix(nCol, vec3<f32>(0.76, 0.34, 0.05), smoothstep(0.28, 0.78, fbm(vec2<f32>(wx * 6.0, rd.y * 22.0))) * 0.72);}else if (isWinterS || u.u_weatherB.x > 0.5) {' +
    'nCol = mix(nCol, vec3<f32>(0.92, 0.95, 1.0), smoothstep(0.32, 0.78, elN) * 0.88);}if (u.u_timeMode > 2.5) {nCol = nCol * 0.22 * nightMoonMul;}' +
    'let valleyMist = exp(-max(0.0, rd.y) * 38.0) * (0.35 + 0.45 * fbm(vec2<f32>(wx * 1.6 - u.u_time * 0.015, 2.3))) * select(0.45, 0.85, u.u_timeMode > 0.5 && u.u_timeMode <= 2.5);' +
    'nCol = mix(nCol, horSky * 0.96 + sunCol * 0.04, clamp(valleyMist, 0.0, 0.78));res = mix(res, mix(horSky * 0.94, nCol, clamp(0.84 - badSky * 0.26 - fogIn * 0.55, 0.16, 0.92)), clamp((nearH - rd.y) / aa * 0.5 + 0.5, 0.0, 1.0));}' +
    'return res;}fn warpedRockNoiseBay(p: vec3<f32>) -> f32 {let q = vec2<f32>(fbm(p.xz * 0.24 + p.y * 0.15), fbm(p.yz * 0.26 + vec2<f32>(4.2, 1.7)));return ridgedFbm(p.xz * 0.42 + p.y * 0.34 + q * 1.65);}' +
    'fn sdBananaRock3D(p_in: vec3<f32>) -> f32 {let rockPos = vec3<f32>(46.5, -0.25, 65.0);let rockH = 13.2 * 1.24;let p = p_in - rockPos;if (abs(p.x) > 19.5 || abs(p.z) > 14.0 || p.y < -1.0 || p.y > rockH + 2.5) {return 9.0;}' +
    'let hNorm = clamp(p.y / max(1.0, rockH), 0.0, 1.0);let arcCurve = (1.0 - cos(hNorm * 1.72)) * 0.68 + pow(hNorm, 2.05) * 0.42;let bendX = -arcCurve * (rockH * 0.72) + sin(hNorm * 3.14159) * (rockH * 0.08);' +
    'let q = vec3<f32>(p.x - bendX, p.y, p.z);let angB = atan2(q.z, q.x);let peelRidge = 1.0 + 0.085 * cos(angB * 5.0 + 0.4);let midBelly = sin(pow(hNorm, 0.78) * 3.14159);let tipPinch = smoothstep(1.0, 0.84, hNorm);' +
    'let baseFoot = smoothstep(0.24, 0.0, hNorm) * 1.45;let rx = (0.14 + (1.35 + 1.85 * midBelly) * tipPinch + baseFoot) * (rockH / 9.8) * peelRidge;' +
    'let rz = (0.14 + (1.05 + 1.45 * midBelly) * tipPinch + baseFoot * 0.85) * (rockH / 9.8) * peelRidge;let k0 = length(vec3<f32>(q.x / max(0.08, rx), 0.0, q.z / max(0.08, rz)));let dBody = (k0 - 1.0) * min(rx, rz);' +
    'let dCap = max(-p.y - 0.5, p.y - rockH);var d = max(dBody, dCap);let crag = warpedRockNoiseBay(p * 1.45) * 0.72 + ridgedFbm(vec2<f32>(p.x * 1.1, p.y * 1.6)) * 0.28;return d - crag * (0.58 * (1.0 - hNorm * 0.62));}' +
    'fn sdFootPier3D(p_in: vec3<f32>, matId: ptr<function, f32>) -> f32 {if (p_in.x < -14.5 || p_in.x > 3.6 || p_in.y < -0.8 || p_in.y > 2.8 || p_in.z < -3.6 || p_in.z > 5.2) {return 6.0;}let plankId = floor(p_in.z / 0.26);' +
    'let plankVar = (hash21(vec2<f32>(plankId, 3.7)) - 0.5) * 0.008;let plankGap = smoothstep(0.016, 0.0, abs(fract(p_in.z / 0.26) - 0.5)) * 0.014;' +
    'let dMainDeck = sdRoundBox3(p_in - vec3<f32>(0.0, 1.98 + plankVar, -0.47), vec3<f32>(2.85, 0.095 - plankGap, 2.48), 0.012);' +
    'let dLeftDeck = sdRoundBox3(p_in - vec3<f32>(-7.6, 1.31 + plankVar, 0.75), vec3<f32>(4.25, 0.085 - plankGap, 3.95), 0.012);let stF = clamp((p_in.x + 3.45) / 0.65, 0.0, 1.0);let stY = 1.32 + floor(stF * 3.0) / 3.0 * 0.66;' +
    'let dLinkStep = sdBox3(p_in - vec3<f32>(-3.12, stY, -0.47), vec3<f32>(0.38, 0.085, 2.48));var d = min(min(dMainDeck, dLeftDeck), dLinkStep);*matId = 8.0;' +
    'let dFrontCurb = sdRoundBox3(p_in - vec3<f32>(0.0, 2.15, 1.91), vec3<f32>(2.86, 0.075, 0.085), 0.014);let dRightCurb = sdRoundBox3(p_in - vec3<f32>(2.78, 2.15, -0.47), vec3<f32>(0.085, 0.075, 2.48), 0.014);' +
    'let dLeftCurb = sdRoundBox3(p_in - vec3<f32>(-7.6, 1.46, 4.62), vec3<f32>(4.25, 0.070, 0.085), 0.014);let beamZ = clamp(round((p_in.z + 0.47) / 1.15) * 1.15 - 0.47, -2.60, 1.85);' +
    'let dBeam = sdBox3(p_in - vec3<f32>(0.0, 1.82, beamZ), vec3<f32>(2.92, 0.085, 0.095));let pileZ = clamp(round((p_in.z + 1.25) / 1.58) * 1.58 - 1.25, -1.25, 1.91);' +
    'let dPile = sdCylY3(vec3<f32>(abs(p_in.x) - 2.68, p_in.y - 0.92, p_in.z - pileZ), 0.135, 1.52);let lPileX = clamp(round((p_in.x + 4.2) / 3.4) * 3.4 - 4.2, -11.0, -4.2);' +
    'let dLeftPile = sdCylY3(vec3<f32>(p_in.x - lPileX, p_in.y - 0.65, p_in.z - 4.52), 0.135, 1.15);let dTimber = min(min(min(dFrontCurb, dRightCurb), dLeftCurb), min(dBeam, min(dPile, dLeftPile)));if (dTimber < d) {d = dTimber;' +
    '*matId = 9.0;}return d;}var<private> g_boat: bool = false;var<private> g_bob: vec2<f32> = vec2<f32>(0.0);fn toHut(p_in: vec3<f32>) -> vec3<f32> {let pw = (p_in - vec3<f32>(-9.5, 0.0, 6.2)) / 1.88;let ca = cos(-0.15);' +
    'let sa = sin(-0.15);return vec3<f32>(pw.x * ca - pw.z * sa, pw.y, pw.x * sa + pw.z * ca);}fn mapBoat(p: vec3<f32>, dIn: f32, matId: ptr<function, f32>) -> f32 {let sc = 1.88;var dBest = dIn;let bobY = g_bob.x;let rollB = g_bob.y;' +
    'let bpRaw = p - vec3<f32>(2.28, 0.11 + bobY, 5.2);let bp = vec3<f32>(bpRaw.x * cos(rollB) - bpRaw.y * sin(rollB), bpRaw.x * sin(rollB) + bpRaw.y * cos(rollB), bpRaw.z);if (abs(bp.x) < 1.1 && abs(bp.y) < 0.8 && abs(bp.z) < 2.2) {' +
    'let zU = clamp(abs(bp.z) / 1.55, 0.0, 1.0);let hullW = 0.56 * cos(zU * 1.42) + 0.04;let keelY = -0.14 + pow(zU, 2.2) * 0.16;' +
    'let dHullOut = max(abs(bp.x) - hullW, max(abs(bp.z) - 1.55, max(keelY - bp.y, bp.y - (0.18 + zU * 0.07))));let dHullIn = max(abs(bp.x) - max(0.02, hullW - 0.055), max(abs(bp.z) - 1.42, (keelY + 0.055) - bp.y));' +
    'let dSeat = sdBox3(bp - vec3<f32>(0.0, 0.07, 0.0), vec3<f32>(hullW - 0.02, 0.022, 0.14));let dOar = sdCapsule3(bp, vec3<f32>(-0.22, 0.12, -0.75), vec3<f32>(0.24, 0.16, 0.85), 0.018, 0.032);' +
    'let dBoat = min(max(dHullOut, -dHullIn), min(dSeat, dOar));if (dBoat * sc < dBest) {dBest = dBoat * sc;*matId = select(8.0, 3.0, bp.y > 0.15 + zU * 0.07 || dOar < 0.02);}}' +
    'let dMoorRope = sdCapsule3(p, vec3<f32>(1.32, 0.82, 4.05), vec3<f32>(2.28, 0.30 + bobY, 3.72), 0.014, 0.014);if (dMoorRope * sc < dBest) {dBest = dMoorRope * sc;*matId = 2.0;}return dBest;}' +
    'fn mapHut(p_in: vec3<f32>, dIn: f32, matId: ptr<function, f32>) -> f32 {var dBest = dIn;let sc = 1.88;let p = toHut(p_in);{let dG = sdBox3(p - vec3<f32>(-0.335, 1.60, 9.6), vec3<f32>(0.26, 1.00, 0.12));if (dG > 0.60) {' +
    'dBest = min(dBest, dG * sc);}else {let dLampPost = sdCylY3(p - vec3<f32>(-0.47, 1.62, 9.6), 0.036, 0.96);let dLampArm = sdBox3(p - vec3<f32>(-0.34, 2.52, 9.6), vec3<f32>(0.18, 0.022, 0.022));' +
    'let dLampCap = sdCylY3(p - vec3<f32>(-0.20, 2.50, 9.6), 0.11, 0.025);let dLampMetal = min(min(dLampPost, dLampArm), dLampCap);if (dLampMetal * sc < dBest) {dBest = dLampMetal * sc;*matId = 3.0;}' +
    'let dLampBulb = length(p - vec3<f32>(-0.20, 2.41, 9.6)) - 0.075;if (dLampBulb * sc < dBest) {dBest = dLampBulb * sc;*matId = 7.0;}}}let dBound = sdBox3(p - vec3<f32>(0.2, 1.1, 6.8), vec3<f32>(6.2, 4.2, 13.5));if (dBound > 0.45) {' +
    'return min(dBest, dBound * sc);}let deckY = 0.74;let wallH = 0.80;{let dG = sdBox3(p - vec3<f32>(0.05, 1.85, 0.12), vec3<f32>(2.02, 2.25, 1.98));if (dG > 0.60) {dBest = min(dBest, dG * sc);}else {' +
    'let dDeck = sdBox3(p - vec3<f32>(0.15, deckY, 0.15), vec3<f32>(1.82, 0.075, 1.72));if (dDeck * sc < dBest) {dBest = dDeck * sc;*matId = 2.0;}let roofBaseY = deckY + wallH * 2.0 - 0.16;let roofSpanX = 1.74;let roofRise = 1.18;' +
    'let clapStep = smoothstep(0.0, 0.85, fract((p.y - deckY) * 5.0)) * 0.016;let gableMaxY = roofBaseY + 0.02 + roofRise * (1.0 - abs(p.x) / roofSpanX);' +
    'let dWallBox = sdBox3(p - vec3<f32>(0.0, deckY + 1.45, 0.0), vec3<f32>(1.32 + clapStep, 1.45, 1.28 + clapStep));let dWall = max(dWallBox, (p.y - gableMaxY) * 0.72);if (dWall * sc < dBest) {dBest = dWall * sc;*matId = 1.0;' +
    'let isPost = (abs(p.x) > 1.18 && abs(p.z) > 1.14) || (abs(p.x) < 0.08 && p.z < -1.20) || (abs(p.y - deckY) < 0.09) || (abs(p.y - (deckY + wallH * 2.0 - 0.08)) < 0.09);if (isPost) {*matId = 3.0;}}' +
    'let dWinGlassS = sdBox3(vec3<f32>(p.x - 1.325, p.y - 1.56, abs(p.z) - 0.56), vec3<f32>(0.018, 0.27, 0.25));let dWinGlassF = sdBox3(p - vec3<f32>(0.54, 1.56, -1.285), vec3<f32>(0.25, 0.27, 0.018));' +
    'let dWinGlass = min(dWinGlassS, dWinGlassF);if (dWinGlass * sc < dBest) {dBest = dWinGlass * sc;*matId = 4.0;}' +
    'let dWinFrameS = max(sdBox3(vec3<f32>(p.x - 1.335, p.y - 1.56, abs(p.z) - 0.56), vec3<f32>(0.028, 0.31, 0.29)), -sdBox3(vec3<f32>(p.x - 1.335, p.y - 1.56, abs(p.z) - 0.56), vec3<f32>(0.04, 0.25, 0.23)));' +
    'let dWinGridS = min(sdBox3(vec3<f32>(p.x - 1.335, p.y - 1.56, abs(p.z) - 0.56), vec3<f32>(0.024, 0.27, 0.014)), sdBox3(vec3<f32>(p.x - 1.335, p.y - 1.56, abs(p.z) - 0.56), vec3<f32>(0.024, 0.014, 0.25)));' +
    'let dWinFrameF = max(sdBox3(p - vec3<f32>(0.54, 1.56, -1.295), vec3<f32>(0.29, 0.31, 0.028)), -sdBox3(p - vec3<f32>(0.54, 1.56, -1.295), vec3<f32>(0.23, 0.25, 0.04)));' +
    'let dWinGridF = min(sdBox3(p - vec3<f32>(0.54, 1.56, -1.295), vec3<f32>(0.014, 0.27, 0.024)), sdBox3(p - vec3<f32>(0.54, 1.56, -1.295), vec3<f32>(0.25, 0.014, 0.024)));' +
    'let dDoorFrame = max(sdBox3(p - vec3<f32>(-0.54, deckY + 0.63, -1.295), vec3<f32>(0.36, 0.63, 0.032)), -sdBox3(p - vec3<f32>(-0.54, deckY + 0.61, -1.295), vec3<f32>(0.30, 0.58, 0.05)));' +
    'let dTrimAll = min(min(min(dWinFrameS, dWinGridS), min(dWinFrameF, dWinGridF)), dDoorFrame);if (dTrimAll * sc < dBest) {dBest = dTrimAll * sc;*matId = 3.0;}' +
    'let dDoorLeaf = sdBox3(p - vec3<f32>(-0.54, deckY + 0.61, -1.288), vec3<f32>(0.30, 0.58, 0.022));if (dDoorLeaf * sc < dBest) {dBest = dDoorLeaf * sc;*matId = 2.0;}' +
    'let dDoorKnob = length(p - vec3<f32>(-0.31, deckY + 0.62, -1.322)) - 0.030;if (dDoorKnob * sc < dBest) {dBest = dDoorKnob * sc;*matId = 7.0;}let dBridgeStep = sdBox3(p - vec3<f32>(0.45, 0.69, 1.78), vec3<f32>(0.88, 0.09, 0.26));' +
    'if (dBridgeStep * sc < dBest) {dBest = dBridgeStep * sc;*matId = 2.0;}let dDeckRail = max(abs(p.x - 1.88) - 0.04, max(abs(p.y - (deckY + 0.34)) - 0.035, abs(p.z - 0.15) - 1.62));if (dDeckRail * sc < dBest) {dBest = dDeckRail * sc;' +
    '*matId = 3.0;}let tileWave = sin(p.z * 22.0) * 0.010;let roofSlopeY = roofBaseY + roofRise * (1.0 - abs(p.x) / roofSpanX);let dRoofTop = (p.y - (roofSlopeY + 0.12 + tileWave)) * 0.72;' +
    'let dRoofBot = ((roofSlopeY - 0.14) - p.y) * 0.72;let dRoofSlab = max(abs(p.x) - roofSpanX, max(abs(p.z) - 1.64, max(dRoofBot, dRoofTop)));' +
    'let dRidgeCap = sdRoundBox3(p - vec3<f32>(0.0, roofBaseY + roofRise + 0.15, 0.0), vec3<f32>(0.095, 0.055, 1.66), 0.014);let dRoof = min(dRoofSlab, dRidgeCap);if (dRoof * sc < dBest) {dBest = dRoof * sc;' +
    '*matId = select(5.0, 3.0, (abs(p.z) > 1.56 || abs(p.x) > roofSpanX - 0.06) && dRidgeCap > 0.01);}if (abs(p.x) > 1.32 && abs(p.x) < roofSpanX - 0.04 && abs(p.z) < 1.56) {let rafZ = round(p.z / 0.44) * 0.44;' +
    'let rafY = roofBaseY + roofRise * (1.0 - abs(p.x) / roofSpanX) - 0.11;let dRafter = sdBox3(p - vec3<f32>(p.x, rafY, rafZ), vec3<f32>(0.08, 0.045, 0.035));if (dRafter * sc < dBest) {dBest = dRafter * sc;*matId = 3.0;}}' +
    'let dChimBody = sdBox3(p - vec3<f32>(0.52, roofBaseY + 1.05, -0.36), vec3<f32>(0.18, 0.52, 0.18));let dChimCap = sdBox3(p - vec3<f32>(0.52, roofBaseY + 1.58, -0.36), vec3<f32>(0.23, 0.045, 0.23));' +
    'let dChim = min(dChimBody, dChimCap);if (dChim * sc < dBest) {dBest = dChim * sc;*matId = select(6.0, 3.0, dChimCap < dChimBody);}let hpX = clamp(round(p.x / 1.26) * 1.26, -1.26, 1.26);' +
    'let hpZ = clamp(round(p.z / 1.22) * 1.22, -1.22, 1.22);let dHutPiles = sdCylY3(p - vec3<f32>(hpX, 0.25, hpZ), 0.095, 0.54);if (dHutPiles * sc < dBest) {dBest = dHutPiles * sc;*matId = 3.0;}' +
    'let dHutLan = length(p - vec3<f32>(1.48, roofBaseY - 0.16, -1.04)) - 0.095;if (dHutLan * sc < dBest) {dBest = dHutLan * sc;*matId = 7.0;}let dCrate2 = sdBox3(p - vec3<f32>(1.36, deckY + 0.18, -0.78), vec3<f32>(0.26, 0.16, 0.20));' +
    'let dBucket = sdCylY3(p - vec3<f32>(1.42, deckY + 0.17, -0.32), 0.13, 0.15);let dNetPole = sdCapsule3(p, vec3<f32>(1.65, deckY + 0.02, 0.85), vec3<f32>(1.84, deckY + 1.15, 0.85), 0.016, 0.014);' +
    'let dNetHoop = sdTireZ3(p - vec3<f32>(1.88, deckY + 1.28, 0.85), 0.16, 0.014);let dPropWood = min(dCrate2, min(dBucket, min(dNetPole, dNetHoop)));if (dPropWood * sc < dBest) {dBest = dPropWood * sc;*matId = 3.0;}}}{' +
    'let dG = sdBox3(p - vec3<f32>(0.45, 0.56, 9.82), vec3<f32>(1.10, 0.90, 8.50));if (dG > 0.60) {dBest = min(dBest, dG * sc);}else {let pierZ0 = 1.48;let pierZ1 = 18.10;let pierCenterX = 0.45;let pierHalfW = 0.86;' +
    'let pierDeckY = 0.70;let plankGroove = smoothstep(0.08, 0.0, abs(fract(p.z * 3.8) - 0.5)) * 0.014;' +
    'let dPierDeck = sdBox3(p - vec3<f32>(pierCenterX, pierDeckY - plankGroove, (pierZ0 + pierZ1) * 0.5), vec3<f32>(pierHalfW, 0.115, (pierZ1 - pierZ0) * 0.5));if (dPierDeck * sc < dBest) {dBest = dPierDeck * sc;*matId = 2.0;}' +
    'let dCurb = sdBox3(vec3<f32>(abs(p.x - pierCenterX) - (pierHalfW - 0.06), p.y - (pierDeckY + 0.075), p.z - (pierZ0 + pierZ1) * 0.5), vec3<f32>(0.050, 0.038, (pierZ1 - pierZ0) * 0.5));if (dCurb * sc < dBest) {dBest = dCurb * sc;' +
    '*matId = 3.0;}let dSideBeam = sdBox3(vec3<f32>(abs(p.x - pierCenterX) - (pierHalfW - 0.05), p.y - (pierDeckY - 0.09), p.z - (pierZ0 + pierZ1) * 0.5), vec3<f32>(0.070, 0.072, (pierZ1 - pierZ0) * 0.5));if (dSideBeam * sc < dBest) {' +
    'dBest = dSideBeam * sc;*matId = 3.0;}if (p.z >= pierZ0 + 0.1 && p.z <= pierZ1 + 0.4) {let pzCell = clamp(round((p.z - 2.2) / 1.85) * 1.85 + 2.2, 2.2, 17.85);let sideSign = select(-1.0, 1.0, p.x >= pierCenterX);' +
    'let farBoost = 1.0 + smoothstep(8.0, 18.0, pzCell) * 0.28;let dPierPile = sdCylY3(p - vec3<f32>(pierCenterX + sideSign * (pierHalfW + 0.05), 0.56, pzCell), 0.112 * farBoost, 0.78);if (dPierPile * sc < dBest) {' +
    'dBest = dPierPile * sc;*matId = 3.0;}let dPileCap = sdCylY3(p - vec3<f32>(pierCenterX + sideSign * (pierHalfW + 0.05), 1.35, pzCell), 0.128 * farBoost, 0.032);if (dPileCap * sc < dBest) {dBest = dPileCap * sc;*matId = 2.0;}' +
    'let dCrossBeam = sdBox3(p - vec3<f32>(pierCenterX, pierDeckY - 0.14, pzCell), vec3<f32>(pierHalfW + 0.09, 0.068, 0.078));if (dCrossBeam * sc < dBest) {dBest = dCrossBeam * sc;*matId = 3.0;}' +
    'let xBraceY = 0.26 + abs(p.x - pierCenterX) * 0.34;let dXBrace = sdBox3(p - vec3<f32>(pierCenterX, xBraceY, pzCell), vec3<f32>(pierHalfW + 0.04, 0.032, 0.028));if (dXBrace * sc < dBest) {dBest = dXBrace * sc;*matId = 3.0;}' +
    'let ropePhase = fract((p.z - 2.2) / 1.85);let ropeSag = sin(ropePhase * 3.14159) * 0.12;let dRopeTop = length(vec2<f32>(abs(p.x - pierCenterX) - (pierHalfW + 0.05), p.y - (1.04 - ropeSag))) - 0.026;' +
    'let dRopeLow = length(vec2<f32>(abs(p.x - pierCenterX) - (pierHalfW + 0.05), p.y - (0.83 - ropeSag * 0.85))) - 0.018;let dRope = min(dRopeTop, dRopeLow);if (p.z >= 2.2 && p.z <= 17.85 && dRope * sc < dBest) {dBest = dRope * sc;' +
    '*matId = 2.0;}}let dCrate1 = sdBox3(p - vec3<f32>(0.07, 0.86, 17.65), vec3<f32>(0.22, 0.14, 0.18));if (dCrate1 * sc < dBest) {dBest = dCrate1 * sc;*matId = 3.0;}let dPierLan = length(p - vec3<f32>(0.85, 0.85, 17.82)) - 0.09;' +
    'if (dPierLan * sc < dBest) {dBest = dPierLan * sc;*matId = 7.0;}}}if (g_boat) {let dG = sdBox3(p - vec3<f32>(2.20, 0.20, 5.2), vec3<f32>(1.00, 0.75, 1.75));if (dG > 0.60) {dBest = min(dBest, dG * sc);}else {' +
    'dBest = mapBoat(p, dBest, matId);}}return dBest;}fn mapBayScene3D(p_in: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;var footMat = 8.0;var dBest = sdFootPier3D(p_in, &footMat);if (dBest < 4.5) {*matId = footMat;}' +
    'let dBanana = sdBananaRock3D(p_in);if (dBanana < dBest) {dBest = dBanana;*matId = 10.0;}return mapHut(p_in, dBest, matId);}fn calcBayNormal3D(p: vec3<f32>) -> vec3<f32> {var m = 0.0;var v = array<f32, 4>(0.0, 0.0, 0.0, 0.0);' +
    'for (var i: i32 = 0;i < 4;i = i + 1) {let o = vec3<f32>(select(0.0, 0.018, i == 1), select(0.0, 0.018, i == 2), select(0.0, 0.018, i == 3));v[i] = mapBayScene3D(p + o, &m);}' +
    'return normalize(vec3<f32>(v[1] - v[0], v[2] - v[0], v[3] - v[0]) + vec3<f32>(0.0, 1e-7, 0.0));}fn calcBayAO3D(p: vec3<f32>, n: vec3<f32>) -> f32 {var occ = 0.0;var sca = 1.0;var m = 0.0;for (var i: i32 = 1;i <= 3;i = i + 1) {' +
    'let hr = 0.12 + 0.24 * f32(i);occ = occ + (hr - mapBayScene3D(p + n * hr, &m)) * sca;sca = sca * 0.68;}return clamp(1.0 - 1.45 * occ, 0.15, 1.0);}fn calcBaySoftShadow3D(ro: vec3<f32>, rd: vec3<f32>) -> f32 {var res = 1.0;' +
    'var t = 0.14;var m = 0.0;for (var i: i32 = 0;i < 10;i = i + 1) {let h = mapBayScene3D(ro + rd * t, &m);res = min(res, 10.0 * h / t);t = t + clamp(h, 0.14, 0.72);if (res < 0.02 || t > 12.0) {break;}}return clamp(res, 0.12, 1.0);}' +
    'fn traceBayScene3D(ro: vec3<f32>, rd: vec3<f32>, maxT: f32, outMat: ptr<function, f32>) -> f32 {let invRdW = 1.0 / select(rd, vec3<f32>(1e-5), abs(rd) < vec3<f32>(1e-5));let ft1 = (vec3<f32>(-15.5, -0.7, -3.5) - ro) * invRdW;' +
    'let ft2 = (vec3<f32>(3.6, 9.8, 5.2) - ro) * invRdW;let fNear = max(max(min(ft1.x, ft2.x), min(ft1.y, ft2.y)), min(ft1.z, ft2.z));let fFar = min(min(max(ft1.x, ft2.x), max(ft1.y, ft2.y)), max(ft1.z, ft2.z));' +
    'if (fFar >= max(0.25, fNear) && fNear <= maxT) {var tf = max(0.25, fNear);let tfEnd = min(maxT, fFar);for (var fi: i32 = 0;fi < 40;fi = fi + 1) {if (tf > tfEnd) {break;}let df = sdFootPier3D(ro + rd * tf, outMat);if (df < 0.008) {' +
    'return tf;}tf = tf + max(0.022, df * 0.82);}}let sc = 1.88;let anchor = vec3<f32>(-9.5, 0.0, 6.2);let ang = -0.15;let ca = cos(ang);let sa = sin(ang);let roW = (ro - anchor) / sc;let rdW = rd / sc;' +
    'let roL = vec3<f32>(roW.x * ca - roW.z * sa, roW.y, roW.x * sa + roW.z * ca);let rdL = vec3<f32>(rdW.x * ca - rdW.z * sa, rdW.y, rdW.x * sa + rdW.z * ca);let invRd = 1.0 / select(rdL, vec3<f32>(1e-5), abs(rdL) < vec3<f32>(1e-5));' +
    'let bMin = vec3<f32>(0.45 - 0.86, 0.64 - 0.085, 1.68);let bMax = vec3<f32>(0.45 + 0.86, 0.64 + 0.085, 18.10);let t1 = (bMin - roL) * invRd;let t2 = (bMax - roL) * invRd;let tMinV = min(t1, t2);let tMaxV = max(t1, t2);' +
    'let tNear = max(max(tMinV.x, tMinV.y), tMinV.z);let tFar = min(min(tMaxV.x, tMaxV.y), tMaxV.z);var tDeck = -1.0;if (tFar >= max(tNear, 0.5) && tNear <= maxT) {tDeck = tNear;}var tBestBay = select(999.0, tDeck, tDeck > 0.0);' +
    'if (tBestBay < 900.0) {*outMat = 2.0;}let ocR = ro - vec3<f32>(40.5, 7.8, 65.0);let bR = dot(ocR, rd);let discR = bR * bR - (dot(ocR, ocR) - 340.0);if (discR > 0.0) {let sqR = sqrt(discR);var tR = max(20.0, -bR - sqR);' +
    'let tREnd = min(min(maxT, tBestBay), -bR + sqR);for (var ir: i32 = 0;ir < 14;ir = ir + 1) {if (tR > tREnd) {break;}let dR = sdBananaRock3D(ro + rd * tR);if (dR < 0.025) {tBestBay = tR;*outMat = 10.0;break;}' +
    'tR = tR + max(0.18, dR * 0.88);}}let hb1 = (vec3<f32>(-2.2, -0.5, -3.8) - roL) * invRd;let hb2 = (vec3<f32>(2.3, 4.2, 18.4) - roL) * invRd;let hbMin = min(hb1, hb2);let hbMax = max(hb1, hb2);' +
    'let hbNear = max(max(hbMin.x, hbMin.y), hbMin.z);let hbFar = min(min(hbMax.x, hbMax.y), hbMax.z);let maxHutT = min(min(maxT, tBestBay), min(68.0, hbFar));var t = max(0.5, hbNear);if (hbFar >= t) {for (var i: i32 = 0;i < 72;' +
    'i = i + 1) {let p = ro + rd * t;if (t > maxHutT || p.y < -0.5) {break;}let d = mapHut(p, 99.0, outMat);let hitEps = 0.011 + t * 0.00085;if (d < hitEps) {return t;}' +
    'let stepD = select(d * 0.90, clamp(d * 0.72, 0.032, 0.24), d < 0.55);t = t + stepD;}}if (tBestBay < 900.0) {return tBestBay;}if (tDeck > 0.0) {*outMat = 2.0;return tDeck;}return -1.0;}fn fadeN(f: f32, freq: f32) -> f32 {' +
    'let k = f * freq;return smoothstep(0.30, 1.60, k);}fn seamN(d: f32, w: f32, f: f32) -> f32 {let g = max(0.0, f * 0.7);return smoothstep(w + g, 0.0, d) * w / (w + g);}' +
    'fn shadeRock(hp: vec3<f32>, hn: vec3<f32>, matId: f32, ao: f32, shd: f32, f: f32, sunDir: vec3<f32>, sunCol: vec3<f32>, horSky: vec3<f32>, badSky: f32) -> vec3<f32> {' +
    'let envL = select(1.0 - badSky * 0.36, 0.26, u.u_timeMode > 2.5);let isSpringS = (abs(u.u_season - 0.0) < 0.2);let isAutumnS = (abs(u.u_season - 2.0) < 0.2);let isWinterS = (abs(u.u_season - 3.0) < 0.2);' +
    'let diff = max(dot(hn, sunDir), 0.0);let hNorm = clamp((hp.y + 0.35) / 16.4, 0.0, 1.0);let crag = warpedRockNoiseBay(hp * 1.45);' +
    'let strata = smoothstep(0.74 - min(0.3, f * 1.6), 0.94 + min(0.3, f * 1.6), 1.0 - abs(sin(hp.y * 5.2 + crag * 3.5)));let goldVein = smoothstep(0.80, 0.96, ridgedFbm(vec2<f32>(hp.x * 1.6, hp.y * 2.1))) * (0.35 + 0.65 * diff);' +
    'var rCol = mix(vec3<f32>(0.18, 0.14, 0.10), vec3<f32>(0.46, 0.37, 0.24), crag);rCol = rCol * (1.0 - strata * 0.34);rCol = mix(rCol, vec3<f32>(0.92, 0.74, 0.24), goldVein * 0.26);' +
    'let crown = smoothstep(0.46, 0.72, hNorm) * smoothstep(0.95, 0.80, hNorm) * smoothstep(0.42, 0.76, crag);var tCol = mix(vec3<f32>(0.03, 0.13, 0.05), vec3<f32>(0.15, 0.30, 0.09), crag);if (isSpringS) {' +
    'tCol = mix(tCol, vec3<f32>(0.96, 0.72, 0.82), 0.68);}else if (isAutumnS) {tCol = mix(tCol, vec3<f32>(0.74, 0.26, 0.04), crag);}else if (isWinterS || u.u_weatherB.x > 0.5) {tCol = mix(tCol, vec3<f32>(0.94, 0.96, 1.0), 0.85);}' +
    'rCol = mix(rCol, tCol, crown * 0.86);rCol = mix(rCol, vec3<f32>(0.025, 0.02, 0.015), smoothstep(0.85, 0.0, hp.y) * 0.88);var litR = rCol * (horSky * 0.42 * ao + sunCol * diff * shd * 1.12) * envL;' +
    'let mistTone = mix(horSky, vec3<f32>(1.0, 0.88, 0.58) * envL, 0.36);return mix(litR, mistTone, 0.30);}' +
    'fn shadeWood(hp: vec3<f32>, hn: vec3<f32>, matId: f32, ao: f32, shd: f32, f: f32, sunDir: vec3<f32>, sunCol: vec3<f32>, horSky: vec3<f32>, badSky: f32) -> vec3<f32> {' +
    'let envL = select(1.0 - badSky * 0.36, 0.26, u.u_timeMode > 2.5);let isNight = (u.u_timeMode > 1.5);let diff = max(dot(hn, sunDir), 0.0);' +
    'let woodG = mix(fbm(vec2<f32>(hp.x * 12.0 + hp.z * 10.0, hp.y * 34.0)), 0.47, fadeN(f, 40.0));let woodFine = mix(noise(vec2<f32>(hp.x * 48.0 + hp.z * 42.0, hp.y * 95.0)), 0.5, fadeN(f, 80.0));' +
    'var alb = mix(vec3<f32>(0.36, 0.20, 0.09), vec3<f32>(0.54, 0.33, 0.16), woodG * 0.7 + woodFine * 0.3);alb = alb * (0.78 + 0.22 * smoothstep(0.0, 0.35, fract(hp.y * 3.33)));if (matId > 8.5) {' +
    'let barkGrain = mix(fbm(vec2<f32>(hp.x * 18.0 + hp.z * 18.0, hp.y * 8.0)), 0.47, fadeN(f, 36.0));alb = mix(vec3<f32>(0.18, 0.11, 0.05), vec3<f32>(0.32, 0.20, 0.10), barkGrain * 0.7 + woodFine * 0.3);}else if (matId > 7.5) {' +
    'let pId = floor(hp.z / 0.26);let pTone = 0.84 + 0.24 * mix(hash21(vec2<f32>(pId, 3.7)), 0.5, fadeN(f, 4.0));let pGrain = mix(fbm(vec2<f32>(hp.x * 4.5 + pId * 7.1, hp.z * 56.0)), 0.47, fadeN(f, 60.0));' +
    'let pSeam = seamN(abs(fract(hp.z / 0.26) - 0.5), 0.022, f / 0.26);alb = mix(vec3<f32>(0.42, 0.26, 0.12), vec3<f32>(0.64, 0.42, 0.21), pGrain * 0.72 + woodFine * 0.28) * pTone * (1.0 - pSeam * 0.65);}else if (matId > 6.5) {' +
    'return select(vec3<f32>(1.0, 0.86, 0.42), vec3<f32>(1.0, 0.82, 0.32) * 2.1, isNight);}else if (matId > 5.5) {alb = vec3<f32>(0.24, 0.16, 0.14) * (0.85 + 0.25 * woodFine);}else if (matId > 4.5) {' +
    'let tileRow = mix(fract((hp.x + hp.z) * 3.2), 0.5, fadeN(f, 4.0));let tileWaveC = 0.80 + 0.20 * sin(hp.z * 17.5) * (1.0 - fadeN(f, 4.0));alb = mix(vec3<f32>(0.18, 0.13, 0.12), vec3<f32>(0.32, 0.23, 0.20), tileRow) * tileWaveC;}' +
    'else if (matId > 3.5) {let winGrad = 0.78 + 0.35 * smoothstep(1.2, 1.9, hp.y);if (isNight) {return vec3<f32>(1.0, 0.76, 0.28) * 1.68 * winGrad;}alb = mix(vec3<f32>(0.14, 0.24, 0.34), vec3<f32>(0.95, 0.65, 0.30), 0.38) * winGrad;}' +
    'else if (matId > 2.5) {alb = vec3<f32>(0.22, 0.13, 0.06) * (0.82 + 0.28 * woodG);}else if (matId > 1.5) {let plankId = floor(hp.z * 3.8);let plankVar = 0.84 + 0.22 * mix(hash21(vec2<f32>(plankId, 4.7)), 0.5, fadeN(f, 3.8));' +
    'let plankSeam = seamN(abs(fract(hp.z * 3.8) - 0.5), 0.065, f * 3.8);alb = vec3<f32>(0.54, 0.35, 0.17) * plankVar * (0.85 + 0.25 * woodFine) * (1.0 - plankSeam * 0.55);}' +
    'alb = mix(alb, vec3<f32>(0.04, 0.03, 0.02), smoothstep(0.35, 0.0, hp.y) * 0.84);var lit = alb * (horSky * (0.36 + 0.24 * max(hn.y, 0.0)) * ao + sunCol * diff * shd * 1.25) * envL;if (isNight) {' +
    'let dL1 = length(hp - vec3<f32>(-6.2, 3.0, 4.4));let dL2 = length(hp - vec3<f32>(-3.6, 1.4, 39.8));let dL3 = length(hp - vec3<f32>(-7.2, 4.5, 24.0));' +
    'lit = lit + vec3<f32>(1.0, 0.76, 0.26) * (exp(-dL1 * 0.42) * 0.90 + exp(-dL2 * 0.48) * 0.80 + exp(-dL3 * 0.34) * 1.15);}if (u.u_hlWorld.w > 0.01 && u.u_timeMode > 0.5) {let eyeBay = u.u_camPosFov.xyz;let toObj = hp - eyeBay;' +
    'let distBay = length(toObj);let rayBay = toObj / max(0.001, distBay);let yawBay = u.u_camAim.x;let beamBay = normalize(vec3<f32>(sin(yawBay), -0.20, cos(yawBay)));let spotBay = smoothstep(0.88, 0.992, dot(rayBay, beamBay));' +
    'let diffBay = max(dot(hn, -rayBay), 0.0) * 0.85 + 0.15;let hlGainBay = select(select(0.95, 1.85, u.u_timeMode > 1.5), 3.65, u.u_timeMode > 2.5);' +
    'lit = lit + alb * vec3<f32>(1.04, 0.98, 0.90) * hlGainBay * 0.42 * spotBay * diffBay * exp(-max(0.0, distBay - 8.0) * 0.022);}return lit;}' +
    'fn shadeStatic(ori: vec3<f32>, dir: vec3<f32>, t: f32, mat: f32, px: f32, L: Lit6, horSky: vec3<f32>) -> vec3<f32> {let hp = ori + dir * t;let hn = calcBayNormal3D(hp);let ao = calcBayAO3D(hp, hn);' +
    'let shd = calcBaySoftShadow3D(hp + hn * 0.03, L.dir);let f = t * px / sqrt(max(0.10, abs(dot(hn, dir))));if (mat > 9.5) {return shadeRock(hp, hn, mat, ao, shd, f, L.dir, L.col, horSky, L.bad);}' +
    'return shadeWood(hp, hn, mat, ao, shd, f, L.dir, L.col, horSky, L.bad);}fn mapSeaCore(p: vec3<f32>, time: f32, amp: f32, detail4: bool) -> f32 {let rawWind = abs(u.u_weatherB.y);let windNorm = clamp(rawWind / 20.0, 0.0, 1.0);' +
    'let effAmp = clamp(amp * 0.28, 0.015, 0.36);let r1 = sin(p.z * 0.85 + p.x * 0.45 + time * 1.15) * 0.018 * (0.4 + windNorm);let r2 = sin(p.z * 1.45 - p.x * 0.92 - time * 1.48) * 0.012 * (0.4 + windNorm);' +
    'var h = (r1 + r2) * (0.5 + effAmp * 2.5);if (detail4) {let ripA = fbm(p.xz * 1.4 + vec2<f32>(time * 0.22, -time * 0.16)) - 0.5;let ripB = fbm(OCT_ROT * p.xz * 3.6 - vec2<f32>(time * 0.31, time * 0.24)) - 0.5;' +
    'h = h + (ripA * 0.65 + ripB * 0.35) * (0.018 + effAmp * 0.09);}return p.y - h;}fn calcCloudShadowSea(p: vec3<f32>, sunDir: vec3<f32>, time: f32, windX: f32, badSky: f32) -> f32 {' +
    'let skyProj = p.xz + sunDir.xz * (420.0 / max(0.18, sunDir.y));let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cUv = skyProj * 0.00082 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
    'var clDen = fbm(cUv * 2.2) * 0.64 + 0.15;if (!LITE6) {clDen = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;}let clCov = smoothstep(mix(0.46, 0.14, badSky), mix(0.82, 0.52, badSky), clDen);' +
    'return clamp(1.0 - clCov * 0.64, 0.32, 1.0);}fn mapHigh(p: vec3<f32>, time: f32, amp: f32) -> f32 {return mapSeaCore(p, time, amp, true);}fn getSeaNormal(p: vec3<f32>, eps: f32, time: f32, amp: f32) -> vec3<f32> {if (LITE6) {' +
    'let h0 = mapHigh(p, time, amp);return normalize(vec3<f32>(mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - h0, eps, mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - h0));}' +
    'let dx = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - mapHigh(vec3<f32>(p.x - eps, p.y, p.z), time, amp);let dz = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - mapHigh(vec3<f32>(p.x, p.y, p.z - eps), time, amp);' +
    'return normalize(vec3<f32>(dx, 2.0 * eps, dz));}fn raymarchSea(ori: vec3<f32>, dir: vec3<f32>, time: f32, amp: f32, pOut: ptr<function, vec3<f32>>) -> f32 {if (dir.y >= -0.0005) {*pOut = ori + dir * 1550.0;return 1550.0;}' +
    'let tPlane = max(0.5, ori.y / max(0.0005, -dir.y));let h = mapHigh(ori + dir * tPlane, time, amp);let tBest = clamp(tPlane + h / max(0.0005, -dir.y), 0.5, 1550.0);*pOut = ori + dir * tBest;return tBest;}' +
    'fn mirUv(e: vec2<f32>) -> vec2<f32> {let asp = u.u_res.x / max(u.u_res.y, 1.0);let top = -u.u_camAim.y / u.u_camPosFov.w;return vec2<f32>(e.x / (asp * 1.12) * 0.5 + 0.5, (e.y - top) / (-1.30 - top));}' +
    'fn mirEye(q: vec2<f32>) -> vec2<f32> {let asp = u.u_res.x / max(u.u_res.y, 1.0);let top = -u.u_camAim.y / u.u_camPosFov.w;return vec2<f32>((q.x * 2.0 - 1.0) * asp * 1.12, min(top - 0.004, mix(top, -1.30, q.y)));}' +
    'fn mirLook(ori: vec3<f32>, p: vec3<f32>, rd: vec3<f32>) -> vec4<f32> {let dim = vec2<f32>(textureDimensions(u_mirT));var s = 12.0;var q = vec2<f32>(0.0);let steps = select(4, 3, LITE6);for (var i: i32 = 0;i < steps;i = i + 1) {' +
    'let x = p + rd * s;q = clamp(mirUv(eyeTo(vec3<f32>(x.x - ori.x, -x.y - ori.y, x.z - ori.z))), vec2<f32>(0.0), vec2<f32>(0.9999));let c = floor(q * dim);let inv = textureLoad(u_mirT, vec2<i32>(c), 0).r;if (inv > 0.0) {' +
    'let d = dirOf(mirEye((c + 0.5) / dim));let tp = ori.y / max(0.0005, -d.y) + 1.0 / inv;let hit = vec3<f32>(ori.x + d.x * tp, -(ori.y + d.y * tp), ori.z + d.z * tp);s = clamp(dot(hit - p, rd), 0.4, 68.0);}}let x = p + rd * s;' +
    'q = mirUv(eyeTo(vec3<f32>(x.x - ori.x, -x.y - ori.y, x.z - ori.z)));let edge = smoothstep(0.0, 0.03, min(min(q.x, 1.0 - q.x), 1.0 - q.y));' +
    'return textureSampleLevel(u_mirC, u_linSamp, clamp(q, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0) * edge;}fn boatOcc(p: vec3<f32>) -> f32 {var m = 0.0;let dPier = sdBox3(p - vec3<f32>(0.45, 0.70, 9.79), vec3<f32>(0.86, 0.115, 8.31));' +
    'return mapBoat(p, dPier * 1.88, &m);}struct BoatHit {t: f32, cov: f32, mat: f32 };fn traceBoat(ori: vec3<f32>, dir: vec3<f32>, maxT: f32, px: f32) -> BoatHit {var o = BoatHit(-1.0, 0.0, 8.0);let ro = toHut(ori);' +
    'let rd = toHut(ori + dir) - ro;let inv = 1.0 / select(rd, vec3<f32>(1e-5), abs(rd) < vec3<f32>(1e-5));let a = (vec3<f32>(1.25, -0.30, 3.45) - ro) * inv;let b = (vec3<f32>(3.05, 0.95, 6.95) - ro) * inv;let lo = min(a, b);' +
    'let hi = max(a, b);var t = max(0.5, max(max(lo.x, lo.y), lo.z));let tEnd = min(maxT, min(min(hi.x, hi.y), hi.z));if (tEnd < t) {return o;}var best = 1.0;let steps = select(40, 26, LITE6);for (var i: i32 = 0;i < steps;i = i + 1) {' +
    'if (t > tEnd) {break;}var m = 8.0;let d = mapBoat(ro + rd * t, 99.0, &m);if (d < 0.011 + t * 0.00085) {return BoatHit(t, 1.0, m);}let k = (d - 0.011 - t * 0.00085) / (t * px);if (k < best) {best = k;o = BoatHit(t, 1.0 - k, m);}' +
    't = t + select(d * 0.90, clamp(d * 0.72, 0.032, 0.24), d < 0.55);}return o;}fn shadeBoat(ori: vec3<f32>, dir: vec3<f32>, t: f32, mat: f32, px: f32, L: Lit6, horSky: vec3<f32>) -> vec3<f32> {let hp = ori + dir * t;' +
    'let sd = toHut(hp + L.dir) - toHut(hp);var v = array<f32, 4>(0.0, 0.0, 0.0, 0.0);var m = 0.0;for (var i: i32 = 0;i < 4;i = i + 1) {' +
    'let o = vec3<f32>(select(0.0, 0.018, i == 1), select(0.0, 0.018, i == 2), select(0.0, 0.018, i == 3));v[i] = mapBoat(toHut(hp + o), 99.0, &m);}' +
    'let hn = normalize(vec3<f32>(v[1] - v[0], v[2] - v[0], v[3] - v[0]) + vec3<f32>(0.0, 1e-7, 0.0));var occ = 0.0;var sca = 1.0;for (var i: i32 = 1;i <= 3;i = i + 1) {let hr = 0.12 + 0.24 * f32(i);' +
    'occ = occ + (hr - boatOcc(toHut(hp + hn * hr))) * sca;sca = sca * 0.68;}let ao = clamp(1.0 - 1.45 * occ, 0.15, 1.0);var res = 1.0;var ts = 0.14;let q0 = toHut(hp + hn * 0.03);for (var i: i32 = 0;i < 10;i = i + 1) {' +
    'let h = boatOcc(q0 + sd * ts);res = min(res, 10.0 * h / ts);ts = ts + clamp(h, 0.14, 0.72);if (res < 0.02) {break;}}let f = t * px / sqrt(max(0.10, abs(dot(hn, dir))));' +
    'return shadeWood(hp, hn, mat, ao, clamp(res, 0.12, 1.0), f, L.dir, L.col, horSky, L.bad);}fn bobNow() -> vec2<f32> {let k = 0.3 + u.u_waveAmp;' +
    'return vec2<f32>(sin(u.u_time * 1.45) * 0.018 * k, sin(u.u_time * 1.15 + 0.8) * 0.045 * k);}fn overlay6(col: vec3<f32>, pre: vec3<f32>, cov: f32, t: f32, wd: f32, px: f32) -> vec3<f32> {let above = col * (1.0 - cov) + pre;' +
    'if (wd >= t) {return above;}let k = clamp(exp(-(t - wd) * 0.92) * 0.72, 0.0, 0.72);let under = col * (1.0 - cov * k) + pre * vec3<f32>(0.42, 0.44, 0.22) * k;' +
    'return mix(above, under, smoothstep(0.0, max(1e-4, t * px * 3.0), t - wd));}fn sq6(v: f32) -> f32 {return v * v;}@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let pix = vec2<i32>(in.pos.xy);' +
    'let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);let fovScale = u.u_camPosFov.w;let px = 2.0 * fovScale / f32(textureDimensions(u_bayC).y);let dir = dirOf(eyeOf((in.v_uv * 2.0 - 1.0) * vec2<f32>(aspWorld, 1.0)));' +
    'let ori = u.u_camPosFov.xyz;let L = light6();let q = pal6();let sunDir = L.dir;let sunCol = L.col;let nightMoonMul = L.moonMul;let moonBrightNight = L.moonB;let badSky = L.bad;let pureFog0 = L.fog;' +
    'let isAutumnS = (abs(u.u_season - 2.0) < 0.2);let wSpX = (dir.x / max(0.28, dir.z)) * (aspWorld / fovScale);let horSky = skyLow(vec3<f32>(dir.x, 0.002, dir.z), L, q);let bayC = textureLoad(u_bayC, pix, 0);' +
    'let bayT = textureLoad(u_bayT, pix, 0).rg;let cov = clamp(bayC.a, 0.0, 1.0);let tS = select(9999.0, 1.0 / max(bayT.x, 1e-5), bayT.x > 0.0);g_bob = bobNow();let boat = traceBoat(ori, dir, tS, px);' +
    'let solidCov = 1.0 - (1.0 - cov) * (1.0 - boat.cov);var col = horSky;if (dir.y >= 0.0 && solidCov < 0.996) {col = evalMountainHorizon(dir, skyAt(dir, L, q), horSky, sunDir, sunCol, badSky, nightMoonMul, pureFog0, px * 0.8);}' +
    'var waterHitDist = 9999.0;if (dir.y < 0.015) {var p = vec3<f32>(0.0);let dist = raymarchSea(ori, dir, u.u_time, u.u_waveAmp, &p);if (dist < tS || cov < 0.996) {waterHitDist = dist;' +
    'if (!(boat.t > 0.0 && boat.cov > 0.996 && boat.t < dist)) {let wShdBay = clamp(textureLoad(u_bayA, pix, 0).r, 0.0, 1.0);let eps = max(0.016, dist * 0.0018);var n = getSeaNormal(p, eps, u.u_time, u.u_waveAmp);' +
    'let wSpeedL = abs(u.u_weatherB.y);let ripUv1 = p.xz * vec2<f32>(3.4, 4.2) + vec2<f32>(u.u_time * (0.28 + wSpeedL * 0.04), -u.u_time * 0.22);' +
    'let ripUv2 = OCT_ROT * p.xz * vec2<f32>(6.8, 7.6) + vec2<f32>(-u.u_time * 0.24, u.u_time * (0.34 + wSpeedL * 0.05));let fw = dist * px / sqrt(max(0.02, -dir.y));let k1 = 1.0 / (1.0 + fw * fw * 36.0);' +
    'let k2 = 1.0 / (1.0 + fw * fw * 200.0);var rGrad1 = vec2<f32>(0.0);var rGrad2 = vec2<f32>(0.0);if (LITE6) {let a1 = fbm(ripUv1);' +
    'rGrad1 = vec2<f32>(fbm(ripUv1 + vec2<f32>(0.1, 0.0)) - a1, fbm(ripUv1 + vec2<f32>(0.0, 0.1)) - a1) * k1;if (k2 > 0.12) {let a2 = fbm(ripUv2);' +
    'rGrad2 = vec2<f32>(fbm(ripUv2 + vec2<f32>(0.06, 0.0)) - a2, fbm(ripUv2 + vec2<f32>(0.0, 0.06)) - a2) * k2;}}else {' +
    'rGrad1 = k1 * vec2<f32>(fbm(ripUv1 + vec2<f32>(0.05, 0.0)) - fbm(ripUv1 - vec2<f32>(0.05, 0.0)), fbm(ripUv1 + vec2<f32>(0.0, 0.05)) - fbm(ripUv1 - vec2<f32>(0.0, 0.05)));' +
    'rGrad2 = k2 * vec2<f32>(fbm(ripUv2 + vec2<f32>(0.03, 0.0)) - fbm(ripUv2 - vec2<f32>(0.03, 0.0)), fbm(ripUv2 + vec2<f32>(0.0, 0.03)) - fbm(ripUv2 - vec2<f32>(0.0, 0.03)));}' +
    'let ripAmtL = (0.28 + clamp(wSpeedL / 20.0, 0.0, 1.0) * 1.15) * exp(-dist * 0.008);n = normalize(n + vec3<f32>((rGrad1.x * 1.6 + rGrad2.x * 1.2) * ripAmtL, 0.0, (rGrad1.y * 1.6 + rGrad2.y * 1.2) * ripAmtL));' +
    'let polCut = clamp(u.u_polarized, 0.0, 1.0);let cosTheta = clamp(max(dot(n, -dir), 0.0), 0.0, 1.0);let fresnel = clamp((0.04 + 0.96 * pow(max(0.0, 1.0 - cosTheta), 4.2)) * mix(0.86, 0.22, polCut), 0.0, 0.92);' +
    'let refrL = refract(dir, n, 0.75);let lakeDepth = clamp(0.45 + max(0.0, dist - 3.2) * 0.11 + max(0.0, p.x + 5.0) * 0.055, 0.35, 6.2);let bedUvL = p.xz + refrL.xz * (lakeDepth / max(0.28, -refrL.y));' +
    'let bedSandN = fbm(bedUvL * 1.6) * 0.6 + mix(noise(bedUvL * 7.5), 0.5, fadeN(fw, 7.5)) * 0.4;let pebCellL = bedUvL * 6.8;let pebIdL = floor(pebCellL);let pebRndL = hash21(pebIdL);' +
    'let pebDotL = (1.0 - fadeN(fw, 7.0)) * smoothstep(0.34, 0.12, length(fract(pebCellL) - 0.5 - (vec2<f32>(hash21(pebIdL + 1.9), hash21(pebIdL + 5.3)) - 0.5) * 0.45)) * step(0.58, pebRndL);' +
    'let weedBedL = smoothstep(0.36, 0.78, fbm(bedUvL * 1.3 + vec2<f32>(sin(u.u_time * 1.1 + p.x * 0.5) * 0.15, 0.0)));let cUvL = bedUvL * 2.1 + n.xz * 2.6 + vec2<f32>(u.u_time * 0.24, -u.u_time * 0.19);' +
    'let caustL = pow(clamp((1.0 - abs(noise(cUvL) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUvL * 1.35) * 2.0 - 1.0)), 0.0, 1.0), 2.8);let litLakeL = select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.34);' +
    'let logSeg1 = sdCapsule3(vec3<f32>(bedUvL.x, 0.0, bedUvL.y), vec3<f32>(2.5, 0.0, 16.5), vec3<f32>(9.8, 0.0, 21.2), 0.24, 0.09);' +
    'let logSeg2 = sdCapsule3(vec3<f32>(bedUvL.x, 0.0, bedUvL.y), vec3<f32>(6.2, 0.0, 18.8), vec3<f32>(8.4, 0.0, 15.6), 0.11, 0.04);' +
    'let logSeg3 = sdCapsule3(vec3<f32>(bedUvL.x, 0.0, bedUvL.y), vec3<f32>(-2.8, 0.0, 24.0), vec3<f32>(1.6, 0.0, 28.5), 0.20, 0.08);let sunkLogMask = smoothstep(0.08, -0.02, min(min(logSeg1, logSeg2), logSeg3));' +
    'var bedColL = mix(vec3<f32>(0.24, 0.22, 0.13), vec3<f32>(0.44, 0.38, 0.20), bedSandN);bedColL = mix(bedColL, mix(vec3<f32>(0.28, 0.26, 0.22), vec3<f32>(0.52, 0.46, 0.30), fract(pebRndL * 13.7)), pebDotL * 0.75);' +
    'bedColL = mix(bedColL, vec3<f32>(0.08, 0.18, 0.07), weedBedL * 0.58);bedColL = mix(bedColL, vec3<f32>(0.11, 0.075, 0.045), sunkLogMask * 0.88);' +
    'bedColL = (bedColL + sunCol * vec3<f32>(0.55, 0.48, 0.18) * caustL * 0.38 * exp(-lakeDepth * 0.55) * (1.0 - badSky * 0.85)) * litLakeL;' +
    'let deepLake = select(vec3<f32>(0.045, 0.145, 0.095), vec3<f32>(0.008, 0.024, 0.024) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let springAqua = select(vec3<f32>(0.06, 0.24, 0.20), vec3<f32>(0.01, 0.04, 0.04) * nightMoonMul, u.u_timeMode > 2.5);let springZone = smoothstep(46.0, 14.0, length(p.xz - vec2<f32>(36.0, 58.0))) * 0.45;' +
    'let goldTint = vec3<f32>(0.24, 0.19, 0.055) * select(1.0, 0.18 * nightMoonMul, u.u_timeMode > 2.5);let clearAbsorb = exp(-vec3<f32>(0.42, 0.30, 0.72) * lakeDepth * mix(1.45, 0.78, polCut));' +
    'let bedVisL = clamp(exp(-lakeDepth * mix(0.68, 0.34, polCut)), 0.0, 0.92);let baseWaterL = mix(mix(deepLake, springAqua, springZone), goldTint, exp(-dist * 0.032) * 0.62);' +
    'let waterBodyL = mix(baseWaterL, bedColL * clearAbsorb, bedVisL);let rDirBay = reflect(dir, n);var refl = skyAt(rDirBay, L, q);' +
    'refl = evalMountainHorizon(rDirBay, refl, horSky, sunDir, sunCol, badSky, nightMoonMul, pureFog0, 0.004 + px);var sea = mix(waterBodyL, refl, fresnel);let bayWaveBlur = clamp((u.u_waveAmp - 0.14) / 1.25, 0.0, 1.0);' +
    'if (rDirBay.y > 0.0 && dist < 400.0) {let mr = mirLook(ori, p, rDirBay);let mk = (0.76 - bayWaveBlur * 0.44) * fresnel;sea = sea * (1.0 - mr.a * mk) + mr.rgb * mk;}sea = sea * mix(0.46, 1.0, wShdBay);if (u.u_timeMode > 1.5) {' +
    'let lampPath1 = exp(-sq6((p.x + 3.3 + n.x * 1.4) * 1.1)) * smoothstep(3.0, 10.0, p.z) * smoothstep(14.0, 10.0, p.z);' +
    'let lampPath2 = exp(-sq6((p.x + 3.1 + n.x * 1.4) * 1.2)) * smoothstep(20.0, 36.5, p.z) * smoothstep(42.0, 36.5, p.z);' +
    'sea = sea + vec3<f32>(1.0, 0.76, 0.26) * (lampPath1 * 0.85 + lampPath2 * 0.75) * (0.65 + 0.35 * sin(p.z * 6.0 - u.u_time * 1.4));if (u.u_timeMode > 2.5 && badSky < 0.6) {' +
    'let moonColPillar = exp(-sq6((wSpX - sunDir.x * 0.88 + n.x * 0.38) * 18.0)) * smoothstep(8.0, 22.0, dist) * exp(-dist * 0.008);' +
    'sea = sea + vec3<f32>(1.0, 0.90, 0.62) * moonColPillar * (0.35 + 0.65 * moonBrightNight) * (1.0 - badSky * 0.85) * 0.72;}}let windNormL = clamp(abs(u.u_weatherB.y) / 20.0, 0.0, 1.0);' +
    'let cloudShdL = calcCloudShadowSea(p, sunDir, u.u_time, u.u_weatherB.y, badSky);let subShaftL = vec3<f32>(0.24, 0.19, 0.05) * caustL * sunCol * 0.075 * exp(-dist * 0.024) * (1.0 - badSky * 0.85) * mix(0.35, 1.0, polCut);' +
    'let gAL = noise(OCT_ROT * p.xz * 11.0 + vec2<f32>(u.u_time * 0.75, -u.u_time * 0.62));let gBL = noise(OCT_ROT * OCT_ROT * p.xz * 18.0 + vec2<f32>(-u.u_time * 0.65, u.u_time * 0.82));' +
    'let sparkL = (1.0 / (1.0 + fw * fw * 160.0)) * smoothstep(0.72, 0.96, gAL * gBL * 1.72) * exp(-dist * 0.014) * pow(max(dot(n, normalize(sunDir - dir)), 0.0), 48.0) * 1.65;' +
    'let specSun = (ggxSeaSpec(n, -dir, sunDir, 0.042, 0.025) * 0.45 + sparkL) * (1.0 - badSky * 0.88) * mix(1.0, 0.16, polCut);sea = (sea + subShaftL) * (0.58 + 0.42 * cloudShdL) + sunCol * cloudShdL * specSun;if (dist < 46.0) {' +
    'let lfUvL = vec2<f32>((p.x + u.u_time * 0.14) * 1.35, (p.z + u.u_time * 0.16 + sin(p.x * 0.5 + u.u_time * 0.4) * 0.3) * 1.35);let lfIdL = floor(lfUvL);let lfRndL = hash21(lfIdL + vec2<f32>(3.7, 7.9));' +
    'if (lfRndL > select(0.84, 0.68, isAutumnS)) {let dLfL = fract(lfUvL) - 0.5 - (vec2<f32>(hash21(lfIdL + 1.5), hash21(lfIdL + 6.1)) - 0.5) * 0.5;if (length(dLfL * vec2<f32>(1.0, 1.7)) < 0.11) {' +
    'let lfColL = select(vec3<f32>(0.85, 0.68, 0.14), vec3<f32>(0.88, 0.28, 0.06), isAutumnS) * select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5);sea = mix(sea, lfColL, 0.88 * exp(-dist * 0.03));}}let riseUvL = p.xz * 0.26;' +
    'let riseIdL = floor(riseUvL);let riseRndL = hash21(riseIdL + vec2<f32>(5.1, 9.2));if (riseRndL > 0.76 && windNormL < 0.65) {let rAgeL = fract(u.u_time * 0.30 + riseRndL * 15.0);' +
    'let rDL = length(fract(riseUvL) - 0.5 - (vec2<f32>(hash21(riseIdL + 1.4), hash21(riseIdL + 5.9)) - 0.5) * 0.5);' +
    'let rRingL = cos((rDL - rAgeL * 0.42) * 72.0) * smoothstep(0.05, 0.0, abs(rDL - rAgeL * 0.42)) * smoothstep(0.0, 0.12, rAgeL) * (1.0 - rAgeL);' +
    'sea = sea + (refl * 0.35 + sunCol * 0.12 * (1.0 - badSky)) * max(0.0, rRingL) * exp(-dist * 0.032);}}let seaCondM = u.u_skyTwilight.w;if (abs(seaCondM - 2.0) < 0.2) {' +
    'sea = mix(sea, vec3<f32>(0.16, 0.22, 0.11) * select(1.0, 0.22 * nightMoonMul, u.u_timeMode > 2.5), 0.58 * exp(-dist * 0.006));}else if (abs(seaCondM - 3.0) < 0.2) {' +
    'let rtBandM = smoothstep(0.38, 0.82, fbm(p.xz * 0.08 + vec2<f32>(u.u_time * 0.04, 0.0)));sea = mix(sea, vec3<f32>(0.36, 0.10, 0.06) * select(1.0, 0.15, u.u_timeMode > 2.5), rtBandM * 0.62 * exp(-dist * 0.005));' +
    'if (u.u_timeMode > 1.5) {sea = sea + vec3<f32>(0.08, 0.52, 1.0) * clamp(rtBandM * 0.28, 0.0, 1.0) * 1.45 * exp(-dist * 0.015);}}else if (abs(seaCondM - 4.0) < 0.2) {' +
    'let kearashiM = smoothstep(0.28, 0.82, fbm(p.xz * 0.18 - vec2<f32>(u.u_time * 0.22, u.u_time * 0.14))) * exp(-dist * 0.012);sea = mix(sea, horSky * 0.92 + vec3<f32>(0.18), kearashiM * 0.56);}' +
    'let fogAmtL = clamp(pureFog0 + u.u_weatherA.y * 0.12, 0.0, 1.0);let fogMixL = clamp(exp(-dist * (0.0008 + pow(max(1e-5, fogAmtL), 1.35) * 0.032)), 0.0, 1.0);col = mix(horSky * 0.94, sea, fogMixL);}}}if (cov > 0.002) {' +
    'var pre = bayC.rgb;if (bayT.y > 0.5) {let hy = ori.y + dir.y * tS;if (abs(hy) < 0.32) {let hx = ori.x + dir.x * tS;let hz = ori.z + dir.z * tS;let lapWave = fbm(vec2<f32>(hx * 0.55 + u.u_time * 0.11, hz * 0.55 - u.u_time * 0.08));' +
    'let lapLace = ridgedFbm(vec2<f32>(hx * 1.4 - u.u_time * 0.14, hy * 5.0 + lapWave * 2.2));let foam = smoothstep(0.26, 0.0, abs(hy - (lapWave - 0.5) * 0.08)) * smoothstep(0.42, 0.84, lapWave * 0.55 + lapLace * 0.45);' +
    'pre = mix(pre, vec3<f32>(0.96, 0.94, 0.86) * select(1.0 - badSky * 0.36, 0.26, u.u_timeMode > 2.5) * cov, foam * 0.40);}}col = overlay6(col, pre, cov, tS, waterHitDist, px);}var solidHitDist = 1550.0;if (cov > 0.5) {' +
    'solidHitDist = min(tS, 1550.0);}if (boat.t > 0.0 && boat.cov > 0.01) {let bc = mix(horSky, shadeBoat(ori, dir, boat.t, boat.mat, px, L, horSky), clamp(exp(-max(0.0, boat.t - 22.0) * 0.008), 0.0, 1.0));' +
    'col = overlay6(col, bc * boat.cov, boat.cov, boat.t, waterHitDist, px);if (boat.cov > 0.5) {solidHitDist = min(solidHitDist, boat.t);}}if (u.u_weatherA.y < 0.2 && u.u_weatherB.x < 0.2) {for (var gi: i32 = 0;gi < 6;gi = gi + 1) {' +
    'let fg = f32(gi);let mx = sin(u.u_time * (0.20 + fg * 0.05) + fg * 2.7) * 0.95;let my = 0.12 + sin(u.u_time * (0.32 + fg * 0.06) + fg * 1.9) * 0.14;let dM = length(vec2<f32>(wSpX - mx, dir.y - my));' +
    'let moteCol = select(vec3<f32>(1.0, 0.88, 0.44), vec3<f32>(1.0, 0.80, 0.30), u.u_timeMode > 1.5);col = col + moteCol * exp(-dM * 52.0) * (0.45 + 0.55 * sin(u.u_time * 1.8 + fg * 5.0)) * select(0.45, 0.95, u.u_timeMode > 1.5);}}' +
    'if (cov < 0.5 && dir.y > 0.01 && dir.y < 0.24 && u.u_timeMode <= 2.5 && badSky < 0.72 && pureFog0 < 0.65) {for (var bi: i32 = 0;bi < 6;bi = bi + 1) {let fbi = f32(bi);' +
    'let bCycle = fract(u.u_time * (0.016 + fbi * 0.0025) + fbi * 0.19);let bx = -0.85 + bCycle * 2.4 + sin(u.u_time * 0.65 + fbi * 2.1) * 0.10;let by = 0.045 + fbi * 0.016 + sin(u.u_time * 0.95 + fbi * 1.7) * 0.008;' +
    'let dBird = vec2<f32>((wSpX - bx) * 1.25, (dir.y - by) * 2.2);if (length(dBird) < 0.026) {let flap = sin(u.u_time * (6.2 + fbi * 0.5) + fbi * 3.0) * 0.45;let wingSpan = 0.014 - fbi * 0.0009;let wx = abs(dBird.x);' +
    'let wingY = pow(wx / max(0.004, wingSpan), 1.4) * 0.0055 * flap;if (wx < wingSpan && abs(dBird.y - wingY) < 0.0010) {let birdCol = mix(vec3<f32>(0.18, 0.14, 0.10), vec3<f32>(0.94, 0.92, 0.88), smoothstep(0.0, wingSpan * 0.5, wx));' +
    'col = mix(col, birdCol, (1.0 - badSky) * (1.0 - pureFog0) * 0.85);}}}}if (u.u_weatherA.y > 0.05) {let rainAmt = clamp(u.u_weatherA.y, 0.0, 2.0);' +
    'let rCol = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rCol * 0.85, clamp(squallBand * rainAmt * 0.34, 0.0, 0.48));}return vec4<f32>(max(col, vec3<f32>(0.0)), solidHitDist);}@fragment fn fs_ridge(in: VsOut) -> @location(0) vec4<f32> {let wx = (in.v_uv.x - 0.5) * 24.0;' +
    'let farH = 0.048 + ridgedFbm(vec2<f32>(wx * 0.82 + 5.1, 1.2)) * 0.165 + fbm(vec2<f32>(wx * 2.1 - 2.4, 2.7)) * 0.055;let treeJag = (ridgedFbm(vec2<f32>(wx * 34.0, 3.1)) - 0.5) * 0.008;' +
    'let nearH = 0.022 + ridgedFbm(vec2<f32>(wx * 1.45 + 1.8, 1.9)) * 0.115 + fbm(vec2<f32>(wx * 3.8, 4.2)) * 0.038 + treeJag;return vec4<f32>(farH, nearH, 0.0, 1.0);}@fragment fn fs_sky(in: VsOut) -> @location(0) vec4<f32> {' +
    'let v = 1.0 - in.v_uv.y;let ey = min(0.9999, v * v);let az = (in.v_uv.x - 0.5) * 3.5;let c = sqrt(max(0.0, 1.0 - ey * ey));return max(skyFull(vec3<f32>(sin(az) * c, ey, cos(az) * c), light6(), pal6()), vec4<f32>(0.0));}' +
    'struct BayOut {@location(0) c: vec4<f32>, @location(1) t: vec4<f32>, @location(2) a: vec4<f32> };@fragment fn fs_bay(in: VsOut) -> BayOut {var o: BayOut;o.c = vec4<f32>(0.0);o.t = vec4<f32>(0.0);o.a = vec4<f32>(1.0);' +
    'let step = vec2<f32>(in.v_uv.x / in.pos.x, (1.0 - in.v_uv.y) / in.pos.y);let uv = in.v_uv + u.u_spotParams[2].xy * step;let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);let px = 2.0 * u.u_camPosFov.w * step.y;' +
    'let ori = u.u_camPosFov.xyz;let dir = dirOf(eyeOf((uv * 2.0 - 1.0) * vec2<f32>(aspWorld, 1.0)));let L = light6();var m = 0.0;let t = traceBayScene3D(ori, dir, 92.0, &m);g_boat = true;if (t > 0.0) {' +
    'let horSky = skyLow(vec3<f32>(dir.x, 0.002, dir.z), L, pal6());let c = mix(horSky, shadeStatic(ori, dir, t, m, px, L, horSky), clamp(exp(-max(0.0, t - 22.0) * 0.008), 0.0, 1.0));o.c = vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);' +
    'o.t = vec4<f32>(1.0 / t, select(0.0, 1.0, m > 9.5), 0.0, 0.0);}if (dir.y < -0.02) {o.a = vec4<f32>(vec3<f32>(calcBaySoftShadow3D(ori + dir * (ori.y / -dir.y) + vec3<f32>(0.0, 0.05, 0.0), L.dir)), 1.0);}return o;}struct MirOut {' +
    '@location(0) c: vec4<f32>, @location(1) t: vec4<f32> };@fragment fn fs_mirror(in: VsOut) -> MirOut {var o: MirOut;o.c = vec4<f32>(0.0);o.t = vec4<f32>(0.0);let step = vec2<f32>(in.v_uv.x / in.pos.x, (1.0 - in.v_uv.y) / in.pos.y);' +
    'let d = dirOf(mirEye(vec2<f32>(in.v_uv.x, 1.0 - in.v_uv.y) + u.u_spotParams[2].xy * step));let ori = u.u_camPosFov.xyz;let tp = min(1500.0, ori.y / max(0.0005, -d.y));let p = vec3<f32>(ori.x + d.x * tp, 0.05, ori.z + d.z * tp);' +
    'let rd = vec3<f32>(d.x, -d.y, d.z);let L = light6();var m = 0.0;g_boat = true;let t = traceBayScene3D(p, rd, 68.0, &m);if (t > 0.0) {let horSky = skyLow(vec3<f32>(d.x, 0.002, d.z), L, pal6());' +
    'o.c = vec4<f32>(max(shadeStatic(p, rd, t, m, 2.0 * u.u_camPosFov.w * step.y * (1.0 + tp / max(1.0, t)), L, horSky), vec3<f32>(0.0)), 1.0);o.t = vec4<f32>(1.0 / t, 0.0, 0.0, 0.0);}return o;}';

  /* ==========================================================================
   * 4-C. SPOT 5（機関裏のせせらぎ）専用 Stage ① 背景＆水面 (fs_main)
   *      原本 SPOT5_brook05.txt の古民家2軒・睡蓮・季節浮遊物・鏡面反射を100%復元
   *      ・池底/岸辺/対岸は 512×512 事前ベイク (u_bakeTex: 16bit高さ+岸Z+対岸Z)
   *      ・地形レイマーチ上限 68 ステップ / 古民家 AABB 早期スキップ / 38m 距離カリング
   *      ・昼間の曇天では障子・ホタルを誤点灯させない厳密条件 (minkaLit)
   * ========================================================================== */
  var SPOT5_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 5.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;@group(0) @binding(3) var u_bakeTex: texture_2d<f32>;' +
    '@group(0) @binding(4) var u_linSamp: sampler;struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
    'var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));' +
    'let p = pts[vid]; var out: VsOut;out.pos = vec4<f32>(p, 0.0, 1.0); out.v_uv = p * 0.5 + 0.5; return out;}const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123); }fn noise(p: vec2<f32>) -> f32 { return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).r;' +
    ' }fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).rg;let p2 = OCT_ROT * p; let p3 = OCT_ROT * p2;' +
    'return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.0009765625, 0.0).rg;' +
    'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0); let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0); let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
    'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn rotY3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);' +
    ' }fn rotX3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c); }fn rotZ3(a: f32) -> mat3x3<f32> {' +
    ' let c = cos(a); let s = sin(a); return mat3x3<f32>(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0); }fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 { let q = abs(p) - b;' +
    ' return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 { return sdBox3(p, b) - r;' +
    ' }fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 { let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h); return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));' +
    ' }fn sdTireZ3(p: vec3<f32>, R: f32, r: f32) -> f32 { return length(vec2<f32>(length(p.xy) - R, p.z)) - r; }fn sdCapsule3(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {' +
    'let pa = p - a; let ba = b - a;let h = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);return length(pa - ba * h) - mix(r1, r2, h);}' +
    'fn sampleBrookBake(xz: vec2<f32>) -> vec4<f32> {let bu = clamp((xz.x + 60.0) / 120.0, 0.0, 1.0) * 0.998046875 + 0.0009765625;let bv = clamp(sqrt(max(0.0, xz.y) / 580.0), 0.0, 1.0) * 0.998046875 + 0.0009765625;' +
    'return textureSampleLevel(u_bakeTex, u_linSamp, vec2<f32>(bu, bv), 0.0);}fn pondShoreZ(x: f32) -> f32 {let bu = clamp((x + 60.0) / 120.0, 0.0, 1.0) * 0.998046875 + 0.0009765625;' +
    'return textureSampleLevel(u_bakeTex, u_linSamp, vec2<f32>(bu, 0.01), 0.0).b * 8.0 + 4.0;}fn pondFarBankZ(x: f32) -> f32 {let bu = clamp((x + 60.0) / 120.0, 0.0, 1.0) * 0.998046875 + 0.0009765625;' +
    'return textureSampleLevel(u_bakeTex, u_linSamp, vec2<f32>(bu, 0.01), 0.0).a * 50.0 + 10.0;}fn getPondBedY(xz: vec2<f32>) -> f32 {let b = sampleBrookBake(xz);' +
    'let hNorm = b.r * 0.99610895 + b.g * 0.00389105;return hNorm * 120.0 - 3.0;}fn voronoiRockBlock(uv: vec2<f32>) -> vec3<f32> {let n = floor(uv - vec2<f32>(0.5)); let f = uv - n;' +
    ' var d1 = 8.0; var d2 = 8.0; var cellId = 0.0;for (var j: i32 = 0; j <= 1; j = j + 1) {for (var i: i32 = 0; i <= 1; i = i + 1) {let g = vec2<f32>(f32(i), f32(j));' +
    ' let c = n + g; let rnd = hash21(c + vec2<f32>(4.1, 8.7));let o = vec2<f32>(hash21(c + vec2<f32>(1.7, 5.3)), hash21(c + vec2<f32>(7.9, 2.1))) * 0.72 + 0.14;' +
    'let r = g + o - f; let d = dot(r, r);if (d < d1) { d2 = d1; d1 = d; cellId = rnd; } else if (d < d2) { d2 = d; }}}return vec3<f32>(cellId, sqrt(max(0.0, d2)) - sqrt(max(0.0, d1)), sqrt(max(0.0, d1)));' +
    '}fn mapBrookPondScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;let gY = getPondBedY(p.xz);var dBest = (p.y - gY) * 0.48;if (dBest < 0.12) {let sz = pondShoreZ(p.x);' +
    'let fz = pondFarBankZ(p.x);if (p.z < sz - 0.32 && p.z > sz - 2.8 && p.y > 0.04) { *matId = 2.0; }else if (abs(p.z - sz) <= 0.52 && p.y > -0.10) { *matId = 3.0;' +
    ' }else if (p.z >= fz - 1.6 && p.y > 0.02) { *matId = 4.0; }}if (p.z > 30.0 && p.z < 52.0 && p.y > -0.2 && p.y < 11.5) {let qRaw1 = p - vec3<f32>(-8.2, 1.25, 37.5);' +
    'let cy1 = cos(-0.24); let sy1 = sin(-0.24);let q1 = vec3<f32>(qRaw1.x * cy1 - qRaw1.z * sy1, qRaw1.y, qRaw1.x * sy1 + qRaw1.z * cy1);if (abs(q1.x) < 5.2 && abs(q1.z) < 4.4 && q1.y > -1.4 && q1.y < 5.4) {' +
    'let sBatter1 = max(0.0, -q1.y) * 0.24;let dBase1 = sdRoundBox3(q1 - vec3<f32>(0.0, -0.58, 0.0), vec3<f32>(3.75 + sBatter1, 0.68, 2.85 + sBatter1), 0.04);' +
    'if (dBase1 < dBest) { dBest = dBase1; *matId = 2.0; }let dVeranda1 = sdBox3(q1 - vec3<f32>(0.0, 0.16, -2.88), vec3<f32>(3.42, 0.08, 0.42));let dStep1 = sdBox3(q1 - vec3<f32>(0.0, -0.06, -3.18), vec3<f32>(1.15, 0.16, 0.24));' +
    'if (min(dVeranda1, dStep1) < dBest) { dBest = min(dVeranda1, dStep1); *matId = 12.0; }let gable1 = 2.25 + 1.85 * (1.0 - abs(q1.x) / 3.85);let dBody1 = max(sdBox3(q1 - vec3<f32>(0.0, 2.05, 0.0), vec3<f32>(3.45, 2.05, 2.55)), (q1.y - gable1) * 0.85);' +
    'if (dBody1 < dBest) {dBest = dBody1;let isWainscot1 = (q1.y < 0.85);let isTimber1 = (abs(q1.x) > 3.28) || (abs(q1.x) < 0.15) || (abs(q1.x - 1.72) < 0.12) || (abs(q1.x + 1.72) < 0.12) || (abs(q1.y - 2.25) < 0.14);' +
    'let isDoor1 = (!isTimber1 && q1.z < -2.35 && q1.y > 0.24 && q1.y < 2.02 && abs(q1.x) < 1.52);*matId = select(select(select(6.0, 8.0, isWainscot1), 12.0, isTimber1), 15.0, isDoor1);' +
    '}let rTop1 = 2.15 + 2.08 * (1.0 - abs(q1.x) / 4.35) + sin(q1.z * 18.0) * 0.022;let dRoof1 = max(abs(q1.x) - 4.35, max(abs(q1.z) - 3.35, max(1.94 - q1.y, (q1.y - rTop1) * 0.84)));' +
    'let dRidge1 = sdBox3(q1 - vec3<f32>(0.0, 4.24, 0.0), vec3<f32>(0.18, 0.14, 3.38));if (min(dRoof1, dRidge1) < dBest) { dBest = min(dRoof1, dRidge1); *matId = 16.0;' +
    ' }}let qRaw2 = p - vec3<f32>(8.2, 1.32, 40.5);let cy2 = cos(0.28); let sy2 = sin(0.28);let q2 = vec3<f32>(qRaw2.x * cy2 - qRaw2.z * sy2, qRaw2.y, qRaw2.x * sy2 + qRaw2.z * cy2);' +
    'if (abs(q2.x) < 7.6 && abs(q2.z) < 5.0 && q2.y > -1.4 && q2.y < 6.8) {let sBatter2 = max(0.0, -q2.y) * 0.24;let dBase2 = sdRoundBox3(q2 - vec3<f32>(0.0, -0.60, 0.0), vec3<f32>(4.75 + sBatter2, 0.70, 3.05 + sBatter2), 0.04);' +
    'if (dBase2 < dBest) { dBest = dBase2; *matId = 2.0; }let dEngawa2 = sdBox3(q2 - vec3<f32>(-0.35, 0.16, -3.08), vec3<f32>(4.05, 0.08, 0.42));if (dEngawa2 < dBest) {' +
    ' dBest = dEngawa2; *matId = 12.0; }let dFence2 = sdBox3(q2 - vec3<f32>(5.65, 0.68, -1.65), vec3<f32>(1.15, 0.72, 0.08));if (dFence2 < dBest) { dBest = dFence2;' +
    ' *matId = 11.0; }let dBody2 = sdBox3(q2 - vec3<f32>(0.0, 1.62, 0.0), vec3<f32>(4.45, 1.62, 2.75));if (dBody2 < dBest) {dBest = dBody2;let colG2 = (abs(q2.x) > 4.28) || (abs(fract((q2.x + 4.45) / 2.225) - 0.5) > 0.45);' +
    'let beamG2 = (q2.y < 0.24) || (abs(q2.y - 1.60) < 0.11) || (abs(q2.y - 3.24) < 0.14);let isShut2 = (q2.z < -2.55) && (abs(q2.x) > 3.65) && (q2.y > 0.24) && (q2.y < 3.10);' +
    'let isWin2 = (!colG2 && !beamG2 && !isShut2 && q2.z < -2.55 && abs(q2.x) < 3.60 && ((q2.y > 1.76 && q2.y < 3.06) || (q2.y > 0.30 && q2.y < 1.46)));*matId = select(select(select(6.0, 12.0, colG2 || beamG2), 8.0, isShut2), 15.0, isWin2);' +
    '}let lrSlope2 = 1.50 + 0.45 * clamp((-q2.z - 2.55) / 0.90, 0.0, 1.0);let dLowRoof2 = max(abs(q2.x) - 5.05, max(abs(q2.z + 0.22) - 3.45, max(1.46 - q2.y, (q2.y - lrSlope2) * 0.85)));' +
    'if (dLowRoof2 < dBest) { dBest = dLowRoof2; *matId = 16.0; }let hipIn2 = max(0.0, abs(q2.x) - 3.95) / 1.35;let rPeak2 = 3.24 + 1.96 * (1.0 - hipIn2 * 0.72);' +
    'let rSlope2 = mix(3.10, rPeak2, clamp(1.0 - abs(q2.z) / 3.55, 0.0, 1.0)) + sin(q2.x * 20.0) * 0.018;let dUpRoof2 = max(abs(q2.x) - 5.30, max(abs(q2.z) - 3.55, max(3.00 - q2.y, (q2.y - rSlope2) * 0.84)));' +
    'if (dUpRoof2 < dBest) { dBest = dUpRoof2; *matId = 16.0; }}}return dBest;}fn calcBrookPondNormal(p: vec3<f32>) -> vec3<f32> {if (p.z > 30.0 && p.z < 52.0 && p.y > -0.2 && p.y < 11.5) {' +
    'var m = 0.0; let e = 0.014;let k1 = vec3<f32>(1.0, -1.0, -1.0); let k2 = vec3<f32>(-1.0, -1.0, 1.0);let k3 = vec3<f32>(-1.0, 1.0, -1.0); let k4 = vec3<f32>(1.0, 1.0, 1.0);' +
    'return normalize(k1 * mapBrookPondScene(p + k1 * e, &m) + k2 * mapBrookPondScene(p + k2 * e, &m) + k3 * mapBrookPondScene(p + k3 * e, &m) + k4 * mapBrookPondScene(p + k4 * e, &m));' +
    '}let ep = 0.12;let hx = getPondBedY(p.xz + vec2<f32>(ep, 0.0)) - getPondBedY(p.xz - vec2<f32>(ep, 0.0));let hz = getPondBedY(p.xz + vec2<f32>(0.0, ep)) - getPondBedY(p.xz - vec2<f32>(0.0, ep));' +
    'return normalize(vec3<f32>(-hx, 2.0 * ep, -hz));}fn calcPondAO(p: vec3<f32>, n: vec3<f32>) -> f32 {var occ = 0.0; var sca = 1.0; var m = 0.0;for (var i: i32 = 1;' +
    ' i <= 3; i = i + 1) {let hr = 0.10 + 0.34 * f32(i);occ = occ + max(0.0, hr - mapBrookPondScene(p + n * hr, &m)) * sca * 1.18;sca = sca * 0.62;}return clamp(1.0 - occ, 0.12, 1.0);' +
    '}fn calcPondShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {if (u.u_skyZenith.w > 0.72 || u.u_timeMode > 2.5) { return 0.75; }var res = 1.0; var t = 0.36; var m = 0.0;for (var i: i32 = 0; i < 3; i = i + 1) {let h = mapBrookPondScene(ro + rd * t, &m);' +
    'res = min(res, 3.2 * h / t);t = t + clamp(h, 0.42, 1.85);if (res < 0.16 || t > 12.0) { break; }}let sunHitZ = ro.z + rd.z * (5.2 / max(0.20, rd.y));let sunHitX = ro.x + rd.x * (5.2 / max(0.20, rd.y));' +
    'let fzShd = pondFarBankZ(sunHitX);let dapple = fbm(vec2<f32>(sunHitX * 0.65 + u.u_time * 0.08, sunHitZ * 0.65)) * 0.65 + ridgedFbm(vec2<f32>(sunHitX * 1.4, sunHitZ * 1.4)) * 0.35;' +
    'let forestCast = smoothstep(fzShd - 5.5, fzShd + 2.5, sunHitZ) * smoothstep(0.26, 0.72, dapple);let sideCast = smoothstep(6.8, 12.5, abs(sunHitX)) * smoothstep(7.5, 16.0, sunHitZ) * smoothstep(0.26, 0.70, dapple);' +
    'let pineHitZ = ro.z + rd.z * (3.1 / max(0.20, rd.y));let pineHitX = ro.x + rd.x * (3.1 / max(0.20, rd.y));let pineNeedle = fbm(vec2<f32>(pineHitX * 2.2 + u.u_time * 0.12, pineHitZ * 2.2)) * 0.6 + ridgedFbm(vec2<f32>(pineHitX * 4.8, pineHitZ * 4.8)) * 0.4;' +
    'let pineLeftUpper = exp(-pow(abs((pineHitX + 4.6) * 0.26), 2.0)) * exp(-pow(abs((pineHitZ - 11.4) * 0.28), 2.0));let pineLeftTip = exp(-pow(abs((pineHitX + 2.1) * 0.34), 2.0)) * exp(-pow(abs((pineHitZ - 12.2) * 0.36), 2.0)) * 0.85;' +
    'let pineLeftCast = max(pineLeftUpper, pineLeftTip) * smoothstep(0.24, 0.66, pineNeedle);let szShd = pondShoreZ(ro.x);let dzShd = ro.z - szShd;let laneWShd = 2.65 + clamp(dzShd * 0.22, 0.0, 3.6);' +
    'let reedPatch = 0.5 + 0.5 * sin(ro.x * 0.48 + 1.1) * cos(ro.z * 0.44 - 0.6);let reedZone = smoothstep(0.2, 8.2, dzShd) * smoothstep(8.5, 6.2, dzShd) * smoothstep(laneWShd - 0.5, laneWShd + 1.1, abs(ro.x - sin(ro.z * 0.12) * 1.1)) * smoothstep(0.24, 0.54, reedPatch);' +
    'let reedShd = reedZone * (0.48 + 0.52 * ridgedFbm(vec2<f32>(ro.x * 3.2 + rd.x * 1.4, ro.z * 3.2 + rd.z * 1.4)));let canopyShadow = clamp(max(max(forestCast, sideCast) * 0.74, max(pineLeftCast * 0.88, reedShd * 0.82)), 0.0, 0.88);' +
    'return clamp((0.32 + 0.68 * res) * (1.0 - canopyShadow), 0.16, 1.0);}fn ggxPondSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {' +
    'let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0); let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001); let vDotH = max(dot(v, h), 0.0);' +
    'let a = rough * rough; let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;let dTerm = a2 / (3.14159265 * denom * denom + 1e-6);let k = (rough + 1.0) * (rough + 1.0) * 0.125;' +
    'let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));let fTerm = f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0);return (dTerm * gTerm * fTerm) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;' +
    '}fn mapBrookWaveH(xz: vec2<f32>, time: f32) -> f32 {let fwb = clamp((u.u_waveAmp - 0.10) / 0.90, 0.0, 1.0);let wDirB = select(sign(u.u_weatherB.y), 1.0, u.u_weatherB.y == 0.0);' +
    'let slowT = time * (0.045 + fwb * 0.045);let n1 = fbm(xz * 0.65 + vec2<f32>(slowT, -slowT * 0.7)) - 0.5;let n2 = fbm(OCT_ROT * xz * 1.4 - vec2<f32>(slowT * 0.8, slowT * 0.6)) - 0.5;' +
    'let flowRip = sin(xz.x * 2.8 + xz.y * 1.9 - time * 2.2) * cos(xz.x * 2.1 - xz.y * 2.6 + time * 1.7) * 0.004;let waveProj = (xz.x * wDirB * 0.85 - xz.y * 0.55) * 1.65 - time * (1.15 + clamp(abs(u.u_weatherB.y) * 0.09, 0.0, 1.2));' +
    'let gentleSwell = sin(waveProj + sin(xz.x * 0.75 + xz.y * 0.65) * 1.2) * (0.0055 + fwb * 0.014);return (n1 * 0.0065 + n2 * 0.0032) * (0.65 + fwb * 0.95) + gentleSwell + flowRip;' +
    '}fn raymarchBrookWater(ori: vec3<f32>, dir: vec3<f32>, time: f32, tOut: ptr<function, f32>) -> bool {if (dir.y >= -0.0003) { return false; }var t = ori.y / (-dir.y);' +
    'if (u.u_spotParams[2].z <= 0.5) {let grazeK = clamp(-dir.y * 8.0, 0.0, 1.0);for (var i: i32 = 0; i < 3; i = i + 1) {let p = ori + dir * min(t, 140.0);' +
    't = (ori.y - mapBrookWaveH(p.xz, time) * grazeK) / (-dir.y);}}*tOut = t;return (t > 1.0 && t < 138.0);' +
    '}fn traceMirrorReflection(pw: vec3<f32>, reflDir: vec3<f32>, wn: vec3<f32>, sunDir: vec3<f32>, sunCol: vec3<f32>, horSky: vec3<f32>, badSky: f32, lScaleB: f32, bWindSpd: f32, isSpringS: bool, isAutumnS: bool, isWinterS: bool) -> vec3<f32> {' +
    'var reflCol = getUnifiedSky(reflDir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);let bSway = sin(u.u_time * (1.75 + bWindSpd * 2.2) + pw.x * 1.1) * (0.04 + bWindSpd * 0.16);' +
    'let rxRefl = pw.x + reflDir.x * max(8.0, (pondFarBankZ(pw.x) - pw.z) / max(0.25, reflDir.z)) + bSway * 0.8;let fzM = pondFarBankZ(rxRefl);let distToFar = max(2.0, fzM - pw.z);' +
    'let treeJag = ridgedFbm(vec2<f32>(rxRefl * 0.48 + wn.x * 1.8, 1.7)) * 4.2 + fbm(vec2<f32>(rxRefl * 0.18, 2.3)) * 2.8;' +
    'let mtnAng = (14.0 + fbm(vec2<f32>(rxRefl * 0.04, 4.1)) * 18.0) / max(60.0, distToFar + 90.0);let treeAng = (5.6 + treeJag) / max(6.0, distToFar);if (reflDir.y < mtnAng) {let mtnPat = fbm(vec2<f32>(rxRefl * 0.08, reflDir.y * 18.0));' +
    'var mtnCol = mix(vec3<f32>(0.14, 0.24, 0.34), vec3<f32>(0.24, 0.36, 0.48), mtnPat) * lScaleB;if (isWinterS) { mtnCol = mix(mtnCol, vec3<f32>(0.72, 0.78, 0.86) * lScaleB, 0.65);' +
    ' }reflCol = mix(reflCol, mix(horSky * 0.92, mtnCol, 0.58), smoothstep(mtnAng, mtnAng * 0.65, reflDir.y));}if (reflDir.y < treeAng && distToFar < 54.0) {' +
    'let pat = fbm(vec2<f32>(rxRefl * 0.35 + bSway * 0.4, reflDir.y * 14.0));let finePat = ridgedFbm(vec2<f32>(rxRefl * 0.95, reflDir.y * 22.0));var surfCol = mix(vec3<f32>(0.038, 0.125, 0.042), vec3<f32>(0.125, 0.275, 0.078), pat * 0.65 + finePat * 0.35);' +
    'if (isSpringS) {let shoreSakuraR = smoothstep(treeAng * 0.68, treeAng * 0.18, reflDir.y) * smoothstep(0.28, 0.62, pat);let mtnSakuraR = smoothstep(0.45, 0.72, pat) * 0.68;' +
    'surfCol = mix(surfCol, vec3<f32>(0.96, 0.82, 0.88), clamp(max(shoreSakuraR * 0.92, mtnSakuraR), 0.0, 0.94));}else if (isAutumnS) {let autMidR = mix(vec3<f32>(0.82, 0.32, 0.05), vec3<f32>(0.92, 0.60, 0.09), finePat);' +
    'surfCol = mix(vec3<f32>(0.42, 0.11, 0.03), autMidR, smoothstep(0.18, 0.84, pat));}else if (isWinterS) { surfCol = mix(vec3<f32>(0.18, 0.22, 0.26), vec3<f32>(0.88, 0.93, 0.98), smoothstep(0.35, 0.78, finePat) * 0.82);' +
    ' }let h1ReflWall = smoothstep(4.2, 2.8, abs(rxRefl + 8.2)) * smoothstep(0.075, 0.025, reflDir.y) * step(0.012, reflDir.y);let h1ReflRoof = smoothstep(4.8, 3.2, abs(rxRefl + 8.2)) * smoothstep(0.115, 0.068, reflDir.y) * smoothstep(0.055, 0.072, reflDir.y);' +
    'let h2ReflWall = smoothstep(5.2, 3.6, abs(rxRefl - 8.2)) * smoothstep(0.088, 0.025, reflDir.y) * step(0.012, reflDir.y);let h2ReflRoof = smoothstep(5.8, 4.0, abs(rxRefl - 8.2)) * smoothstep(0.135, 0.080, reflDir.y) * smoothstep(0.065, 0.084, reflDir.y);' +
    'let pineR1 = exp(-pow(abs((rxRefl + 16.4) * 0.55), 2.0)) * smoothstep(0.15, 0.02, reflDir.y);let pineR2 = exp(-pow(abs((rxRefl + 0.6) * 0.65), 2.0)) * smoothstep(0.13, 0.02, reflDir.y);' +
    'let pineR3 = exp(-pow(abs((rxRefl - 17.6) * 0.55), 2.0)) * smoothstep(0.16, 0.02, reflDir.y);let houseWallAll = clamp(h1ReflWall + h2ReflWall, 0.0, 1.0);' +
    'let houseRoofAll = clamp(h1ReflRoof + h2ReflRoof, 0.0, 1.0);let pineReflAll = clamp((pineR1 + pineR2 + pineR3) * (0.55 + 0.45 * finePat), 0.0, 0.92);surfCol = mix(surfCol, vec3<f32>(0.76, 0.73, 0.66), houseWallAll * 0.85);' +
    'surfCol = mix(surfCol, select(vec3<f32>(0.08, 0.11, 0.16), vec3<f32>(0.55, 0.60, 0.68), isWinterS), houseRoofAll * 0.88);surfCol = mix(surfCol, select(vec3<f32>(0.025, 0.085, 0.038), vec3<f32>(0.38, 0.45, 0.52), isWinterS), pineReflAll * 0.82);' +
    'let litSurf = surfCol * (horSky * 0.58 + sunCol * 0.48) * lScaleB;let treeMask = smoothstep(treeAng, treeAng * 0.78, reflDir.y) * smoothstep(54.0, 12.0, distToFar) * (1.0 - bWindSpd * 0.18);' +
    'reflCol = mix(reflCol, litSurf, clamp(max(treeMask * 0.92, max(houseWallAll, houseRoofAll) * 0.90), 0.0, 0.95));}if (reflDir.y > 0.02 && pw.z < 20.0) {' +
    'let tPine = (2.85 - pw.y) / max(0.08, reflDir.y);if (tPine > 0.5 && tPine < 20.0) {let pHit = pw + reflDir * tPine;let pNoise = fbm(vec2<f32>(pHit.x * 2.0 + bSway * 1.4, pHit.z * 2.0)) * 0.6 + ridgedFbm(vec2<f32>(pHit.x * 5.0, pHit.z * 5.0)) * 0.4;' +
    'let leftTrunk = exp(-pow(abs((pHit.x + 6.4) * 0.45), 2.0)) * exp(-pow(abs((pHit.z - 10.5) * 0.35), 2.0));let leftBoughA = exp(-pow(abs((pHit.x + 3.8) * 0.28), 2.0)) * exp(-pow(abs((pHit.z - 11.4) * 0.30), 2.0));' +
    'let leftBoughB = exp(-pow(abs((pHit.x + 1.8) * 0.36), 2.0)) * exp(-pow(abs((pHit.z - 12.2) * 0.38), 2.0)) * 0.82;let pineMask = smoothstep(0.24, 0.64, max(leftTrunk, max(leftBoughA, leftBoughB)) * (0.48 + pNoise * 0.88));' +
    'let pineCol = select(vec3<f32>(0.016, 0.048, 0.020), vec3<f32>(0.42, 0.48, 0.55), isWinterS) * lScaleB;reflCol = mix(reflCol, pineCol, pineMask * 0.94 * (1.0 - bWindSpd * 0.22));' +
    '}}let szRefl = pondShoreZ(pw.x);let dFromNear = pw.z - szRefl;let laneWRefl = 3.05 + clamp(dFromNear * 0.26, 0.0, 4.2);let sideMaskR = smoothstep(laneWRefl - 0.5, laneWRefl + 1.4, abs(pw.x - sin(pw.z * 0.12) * 1.1));' +
    'if (sideMaskR > 0.02 && dFromNear > -0.3 && dFromNear < 12.5) {let reedCellR = (pw.x + wn.x * 0.35 + bSway * 0.45) / 0.22;let rIdR = floor(reedCellR);' +
    'let rRndR = hash21(vec2<f32>(rIdR, 8.1));let reedPatchR = 0.5 + 0.5 * sin(pw.x * 0.55 + 1.2) * cos(pw.z * 0.48 - 0.7);let reedDensR = sideMaskR * smoothstep(0.28, 0.62, reedPatchR) * (0.58 + 0.42 * fbm(vec2<f32>(pw.x * 0.42, dFromNear * 0.44)));' +
    'let reedHR = (1.25 + fract(rRndR * 17.0) * 1.55) * reedDensR;if (rRndR > (1.0 - reedDensR * 0.96) && dFromNear < reedHR * 2.1) {let bladeWR = mix(0.28, 0.04, dFromNear / max(0.2, reedHR * 2.1));' +
    'if (abs(fract(reedCellR) - 0.5) < bladeWR) {reflCol = mix(reflCol, select(vec3<f32>(0.022, 0.095, 0.030), vec3<f32>(0.24, 0.19, 0.10), isAutumnS || isWinterS) * lScaleB, 0.92 * smoothstep(reedHR * 2.1, 0.0, dFromNear) * (1.0 - bWindSpd * 0.25));' +
    '}}}return reflCol;}fn getBrookWaterNormal(xz: vec2<f32>, time: f32) -> vec3<f32> {let freshWaveB = clamp((u.u_waveAmp - 0.10) / 0.90, 0.0, 1.0);let wVecB = vec2<f32>(clamp(u.u_weatherB.y * 0.04, -0.48, 0.48), clamp(u.u_boatA.x * 0.48, -0.48, 0.48));' +
    'let st = time * (0.055 + freshWaveB * 0.065);let windLane = smoothstep(0.32, 0.72, fbm(vec2<f32>(xz.x * 0.08 + xz.y * 0.14 + st * 0.3 + wVecB.x, xz.y * 0.07 - st * 0.2 + wVecB.y)));' +
    'let calmFactor = mix(0.24, 1.0, windLane) * (0.34 + freshWaveB * 0.56);let rip1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (xz * 1.6 + vec2<f32>(st * (0.9 + wVecB.x * 2.2), -st * (0.7 - wVecB.y * 2.2))) * 0.032, 0.0).rgb - 0.5;' +
    'let rip2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * xz * 4.2 + vec2<f32>(-st * 1.1 + wVecB.x * 0.9, st * 0.8 + wVecB.y * 0.9)) * 0.048, 0.0).rgb - 0.5;' +
    'let rip3 = textureSampleLevel(u_noiseTex, u_noiseSamp, (xz * 11.5 + vec2<f32>(st * 1.5, st * 1.2)) * 0.076, 0.0).rgb - 0.5;let ripCap = textureSampleLevel(u_noiseTex, u_noiseSamp, (xz * 18.5 + vec2<f32>(wVecB.x * time * 0.8, wVecB.y * time * 0.8)) * 0.090, 0.0).rgb - 0.5;' +
    'let wDirNB = select(sign(u.u_weatherB.y), 1.0, u.u_weatherB.y == 0.0);let bWavePh = (xz.x * wDirNB * 0.85 - xz.y * 0.55) * 1.75 - time * (1.2 + clamp(abs(u.u_weatherB.y) * 0.09, 0.0, 1.2));' +
    'let bWaveSlp = cos(bWavePh + sin(xz.x * 0.7 + xz.y * 0.6)) * 0.014 * (0.35 + freshWaveB);var slp = (rip1.rg * 0.024 + rip2.gb * 0.016 + rip3.rb * 0.008 + ripCap.rg * 0.007 * (0.35 + freshWaveB)) * calmFactor + vec2<f32>(wDirNB * bWaveSlp, -bWaveSlp * 0.65);' +
    'let rainRipAmtB = smoothstep(0.05, 0.90, u.u_weatherA.y) * (1.0 - smoothstep(0.52, 0.95, freshWaveB));if (rainRipAmtB > 0.02) {let rpUv = xz * 4.6;let rpCell = floor(rpUv);' +
    'let rnd = hash21(rpCell);if (rnd > mix(0.86, 0.34, rainRipAmtB)) {let age = fract(time * 1.65 + rnd * 11.0);let rpOffB = (vec2<f32>(hash21(rpCell + 1.3), hash21(rpCell + 5.7)) - 0.5) * 0.42;' +
    'let rpDeltaB = fract(rpUv) - 0.5 - rpOffB;let d = length(rpDeltaB);let ring = cos((d - age * 0.44) * 52.0) * smoothstep(0.09, 0.0, abs(d - age * 0.44)) * (1.0 - age);' +
    'slp = slp + normalize(rpDeltaB + vec2<f32>(1e-4, 1e-4)) * ring * 0.14 * rainRipAmtB;}}return normalize(vec3<f32>(slp.x, 1.0, slp.y));}' +
    'fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32) -> vec3<f32> {' +
    'let y = max(e.y, 0.0); let isSnowW = (u.u_weatherB.x > 0.5);var zenith = vec3<f32>(0.048, 0.195, 0.520); var horizon = vec3<f32>(0.56, 0.74, 0.84); var sunCol = vec3<f32>(1.08, 0.96, 0.80);' +
    'let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonNightLum = select(0.0, pow(max(0.0, moonNightIllum), 2.1), moonNightIllum > 1e-4);' +
    'if (timeMode > 2.5) {let skyMoonK = mix(0.12, 0.72, moonNightLum);zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);' +
    'horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);' +
    '} else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32); horizon = vec3<f32>(1.12, 0.44, 0.12); sunCol = vec3<f32>(1.15, 0.54, 0.18);} else if (timeMode > 0.5) {' +
    'zenith = vec3<f32>(0.075, 0.245, 0.62); horizon = vec3<f32>(1.08, 0.66, 0.36); sunCol = vec3<f32>(1.10, 0.80, 0.52);}if (isSnowW && timeMode < 2.5) { zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75);' +
    ' horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80); }let optRay = 1.0 - exp(-y * 4.8); var midSky = mix(horizon, zenith, 0.46);if (timeMode > 0.5 && timeMode <= 2.5) {' +
    'let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));' +
    '}var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0); let mieForward = pow(max(0.0, sDot), 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;' +
    'sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), exp(-y * 22.0) * (1.0 - badSky * 0.55) * 0.18);if (timeMode <= 2.5) {let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
    'let sunCorona = (pow(max(0.0, sDot), 16.0) * 0.14 + pow(max(0.0, sDot), 140.0) * 0.55 + pow(max(0.0, sDot), 900.0) * 2.2) * (1.0 - badSky * 0.92);sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);' +
    '} else {let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
    'let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);' +
    'let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0; let cell1 = floor(starGrid1); let rnd1 = hash21(cell1);let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;' +
    'let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7; let cell2 = floor(starGrid2); let rnd2 = hash21(cell2);' +
    'let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, fract(rnd1 * 37.3 + rnd2 * 19.1)));' +
    'let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * (0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2)) * starElev;' +
    '}if (e.y > 0.012) {let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'sky = mix(sky, select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5), cirrusWisp * 0.26);' +
    'let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;let clDensity = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;' +
    'let sunStepUv = cUv + sunDir.xz * 0.045;let clTrans = exp(-max(0.0, (fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32) - clDensity + 0.18) * 4.2);' +
    'let silverLining = (pow(max(0.0, sDot), 5.0) * 0.42 + pow(max(0.0, sDot), 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);' +
    'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));' +
    'if (timeMode > 2.5) { clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum; clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum; }var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.14, 0.0, 1.0));' +
    'if (badSky > 0.1) { clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92); }sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));' +
    '}var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) { overcastBase = vec3<f32>(0.025, 0.04, 0.07);' +
    ' }sky = mix(sky, overcastBase, badSky * 0.78);if (u.u_weatherA.z > 0.05) {let fogAmt = clamp(u.u_weatherA.z, 0.0, 1.0);let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));' +
    'let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));let sunGlowFog = (pow(max(0.0, sDot), 4.0) * 0.18 + pow(max(0.0, sDot), 16.0) * 0.14) * (1.0 - fogAmt * 0.45);' +
    'var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;if (timeMode > 1.5 && timeMode <= 2.5) { fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;' +
    ' }else if (timeMode > 2.5) { fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4; }sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));' +
    '}return sky;}@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;' +
    ' sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + u.u_weatherA.z * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);' +
    'let isSpringS = (abs(u.u_season - 0.0) < 0.2); let isSummerS = (abs(u.u_season - 1.0) < 0.2); let isAutumnS = (abs(u.u_season - 2.0) < 0.2); let isWinterS = (abs(u.u_season - 3.0) < 0.2);' +
    'var sunDir = normalize(vec3<f32>(0.28, 0.62, 0.73)); var sunCol = vec3<f32>(1.0, 0.97, 0.92);let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);' +
    'let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);let nightMoonMul = select(1.0, 0.14 + 0.65 * moonBrightNight, u.u_timeMode > 2.5);' +
    'let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;let fovScale = u.u_camPosFov.w; let spEye = sp * (1.0 - 0.036 * dot(sp, sp));let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));' +
    'let cyPan = cos(camPanYaw); let syPan = sin(camPanYaw);let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));' +
    'let hlPower = max(0.0, u.u_hlWorld.w);let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);let hlAim = normalize(vec3<f32>(syPan, basePitch - 0.03, cyPan));let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;' +
    'let aspWorld = u.u_res.x / max(u.u_res.y, 1.0); var solidHitDist = 1550.0;let wSpX = (dir.x / max(0.28, dir.z)) * (aspWorld / fovScale);let fwWaterLevel = 0.0;' +
    'var horSky = vec3<f32>(0.0);var col = horSky;var tHitB = 1.1; var hitTerrainB = false;' +
    'let isLakeBrook = true; let pureFog5 = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5); let minkaLit = (u.u_timeMode > 1.5) || ((u.u_weatherA.y + pureFog5 + u.u_weatherA.w + u.u_weatherB.x) > 0.65);if (isLakeBrook) {' +
    'let sElevSeason = select(select(select(0.54, 0.44, isAutumnS), 0.36, isWinterS), 0.64, isSummerS);sunDir = normalize(vec3<f32>(0.54, sElevSeason, -0.46));' +
    'var daySunTint = vec3<f32>(3.85, 3.55, 3.10);if (isSpringS) { daySunTint = vec3<f32>(3.75, 3.48, 3.05); }else if (isSummerS) { daySunTint = vec3<f32>(4.45, 4.18, 3.72);' +
    ' }else if (isAutumnS) { daySunTint = vec3<f32>(4.10, 3.25, 2.35); }else if (isWinterS) { daySunTint = vec3<f32>(3.40, 3.45, 3.65); }sunCol = daySunTint;' +
    'if (u.u_timeMode > 2.5) { sunDir = normalize(vec3<f32>(-0.35, 0.46, 0.82)); sunCol = vec3<f32>(0.68, 0.78, 0.96) * (0.10 + 0.72 * moonBrightNight); }else if (u.u_timeMode > 1.5) {' +
    ' sunDir = normalize(vec3<f32>(-0.62, 0.20, -0.38)); sunCol = vec3<f32>(3.85, 1.68, 0.54); }else if (u.u_timeMode > 0.5) { sunDir = normalize(vec3<f32>(0.62, 0.24, -0.40));' +
    ' sunCol = vec3<f32>(3.45, 2.42, 1.52); }horSky = getUnifiedSky(vec3<f32>(dir.x, 0.002, dir.z), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'col = horSky;var tWaterB = 999.0;let hitWaterB = raymarchBrookWater(ori, dir, u.u_time, &tWaterB);' +
    'let maxMarchTB = select(580.0, min(580.0, tWaterB + 0.03), hitWaterB);var prevTB = 1.1; var matIdB = 1.0;for (var bi: i32 = 0; bi < 80; bi = bi + 1) {' +
    'let pB = ori + dir * tHitB;if (pB.z > 575.0 || tHitB > maxMarchTB || pB.y < -0.04) { break; }' +
    'if (pB.z > 9.5 && pB.z < 28.8 && abs(pB.x) < 17.0 && pB.y > 0.0) {var tJ = (29.0 - ori.z) / max(dir.z, 0.05);if (abs(dir.x) > 0.00001) { tJ = min(tJ, (select(-17.5, 17.5, dir.x > 0.0) - ori.x) / dir.x); }' +
    'if (tJ > tHitB) { prevTB = tHitB; tHitB = min(tJ, maxMarchTB + 0.01); continue; }}let dB = mapBrookPondScene(pB, &matIdB);if (dB < 0.004 + tHitB * 0.00015) {' +
    'hitTerrainB = true;for (var bj: i32 = 0; bj < 6; bj = bj + 1) {let tMidB = (prevTB + tHitB) * 0.5;if (mapBrookPondScene(ori + dir * tMidB, &matIdB) < 0.0) {' +
    ' tHitB = tMidB; } else { prevTB = tMidB; }}break;}prevTB = tHitB;let qH1 = max(abs(pB.x + 8.2) - 5.6, max(abs(pB.z - 37.5) - 5.0, pB.y - 6.2));let qH2 = max(abs(pB.x - 8.2) - 7.8, max(abs(pB.z - 40.5) - 6.0, pB.y - 7.2));let qH = min(qH1, qH2);' +
    'var stB = max(0.05 + tHitB * 0.008, dB * 2.0833333 * select(0.8, 1.1, tHitB > 70.0));if (qH <= 0.0) { stB = max(0.02, dB * 0.85); } else if (stB > qH + 0.05) { stB = max(qH + 0.05, 0.05 + tHitB * 0.004); }tHitB = tHitB + stB;' +
    '}if (!hitTerrainB && !hitWaterB && dir.y < 0.16) {hitTerrainB = true;if (tHitB >= 400.0) { tHitB = clamp(max(tHitB, 460.0), 60.0, 575.0); }matIdB = 4.0;}if (!hitTerrainB && !hitWaterB) { col = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y); }let lScaleB = select(1.0, 0.24 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.35);' +
    'if (hitTerrainB && (!hitWaterB || tHitB <= tWaterB)) {let hp = ori + dir * tHitB; solidHitDist = tHitB;var n = calcBrookPondNormal(hp);let gLow = fbm(hp.xz * 0.45 + hp.y * 0.3);' +
    'let gMed = ridgedFbm(hp.xz * 1.4 - hp.y * 0.8);let gFine = noise(hp.xz * 28.0 + hp.y * 24.0);let gMicro = noise(hp.xz * 76.0 - hp.y * 68.0);var alb = vec3<f32>(0.18, 0.32, 0.09);' +
    'var roughSpec = 0.06;if (matIdB > 15.5) {let kawaraWave = sin(hp.x * 26.0 + hp.z * 8.0);let kawaraRib = 0.72 + 0.28 * kawaraWave;let kawaraTier = 0.78 + 0.22 * smoothstep(0.0, 0.3, fract(hp.y * 8.5));' +
    'let isEaveUnder = (n.y < -0.2);let rafterTick = select(1.0, 0.35 + 0.65 * step(0.55, fract(hp.x * 4.2)), isEaveUnder);alb = select(mix(vec3<f32>(0.06, 0.08, 0.13), vec3<f32>(0.18, 0.22, 0.30), gFine) * kawaraRib * kawaraTier, vec3<f32>(0.42, 0.32, 0.22) * rafterTick, isEaveUnder);' +
    'n = normalize(n + vec3<f32>(cos(hp.x * 26.0) * 0.36, 0.0, (gFine - 0.5) * 0.26));roughSpec = 0.32;if (isWinterS && !isEaveUnder) { alb = mix(alb, vec3<f32>(0.94, 0.97, 1.0), smoothstep(0.58, 0.88, n.y) * smoothstep(0.35, 0.72, kawaraWave * 0.5 + 0.5) * 0.68);' +
    ' }} else if (matIdB > 14.5) {let sash = step(0.18, fract(hp.x * 3.8)) * step(0.18, fract(hp.y * 3.6));let skyWinRefl = getUnifiedSky(reflect(dir, n), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y);' +
    'let glassRefl = mix(vec3<f32>(0.08, 0.14, 0.20), skyWinRefl * 0.85, 0.65);let dayWin = mix(vec3<f32>(0.14, 0.08, 0.05), glassRefl, sash);let nightWin = mix(vec3<f32>(0.12, 0.07, 0.04), vec3<f32>(1.0, 0.78, 0.30) * 2.4, sash);' +
    'alb = select(dayWin, nightWin, minkaLit);roughSpec = 0.45;} else if (matIdB > 13.5) {alb = mix(vec3<f32>(0.96, 0.82, 0.20), vec3<f32>(0.98, 0.94, 0.56), gMicro);' +
    '} else if (matIdB > 12.5) {alb = mix(vec3<f32>(0.36, 0.16, 0.62), vec3<f32>(0.68, 0.42, 0.88), gMicro);} else if (matIdB > 11.5) {alb = mix(vec3<f32>(0.10, 0.07, 0.05), vec3<f32>(0.22, 0.16, 0.11), gFine);' +
    '} else if (matIdB > 10.5) {alb = mix(vec3<f32>(0.58, 0.48, 0.28), vec3<f32>(0.84, 0.76, 0.56), gMicro);} else if (matIdB > 9.5) {let sedgeVar = fbm(hp.xz * 6.0 + hp.y * 4.0);' +
    'alb = mix(vec3<f32>(0.02, 0.16, 0.03), vec3<f32>(0.14, 0.36, 0.07), sedgeVar);if (isAutumnS || isWinterS) { alb = mix(vec3<f32>(0.26, 0.22, 0.08), vec3<f32>(0.48, 0.38, 0.16), sedgeVar);' +
    ' }} else if (matIdB > 8.5) {let reedCol = mix(vec3<f32>(0.14, 0.34, 0.06), vec3<f32>(0.42, 0.56, 0.16), clamp(hp.y * 0.6 + gFine * 0.4, 0.0, 1.0));alb = select(reedCol, mix(vec3<f32>(0.48, 0.36, 0.14), vec3<f32>(0.72, 0.58, 0.26), gFine), isAutumnS || isWinterS);' +
    '} else if (matIdB > 7.5) {let cedarPlank = 0.76 + 0.24 * sin(hp.x * 42.0) * (0.85 + 0.15 * gMicro);alb = vec3<f32>(0.16, 0.08, 0.04) * cedarPlank;n = normalize(n + vec3<f32>(cos(hp.x * 42.0) * 0.25, 0.0, 0.0));' +
    '} else if (matIdB > 6.5) {let bladeVar = fbm(hp.xz * 5.2 + hp.y * 3.4);alb = mix(vec3<f32>(0.05, 0.24, 0.04), vec3<f32>(0.26, 0.50, 0.10), clamp(hp.y * 0.65 + bladeVar * 0.35, 0.0, 1.0));' +
    'if (isAutumnS || isWinterS) { alb = mix(vec3<f32>(0.36, 0.26, 0.09), vec3<f32>(0.62, 0.50, 0.20), bladeVar); }} else if (matIdB > 5.5) {let isBeam = (fract(hp.x * 0.85) < 0.12 || fract(hp.y * 1.45) < 0.14);' +
    'let isShoji = (!isBeam && fract(hp.x * 0.85 + 0.42) < 0.46 && fract(hp.y * 1.45 + 0.38) < 0.50);let plasterTex = 0.88 + 0.12 * gFine + (gMicro - 0.5) * 0.08;' +
    'let eaveShadow = mix(0.56, 1.0, smoothstep(3.35, 2.45, hp.y));let plasterBase = select(vec3<f32>(0.88, 0.85, 0.78), vec3<f32>(0.78, 0.75, 0.68), isWinterS) * plasterTex * eaveShadow;' +
    'let shojiCol = select(vec3<f32>(0.94, 0.90, 0.78) * eaveShadow, vec3<f32>(1.0, 0.76, 0.28) * 2.1, minkaLit);alb = select(select(plasterBase, shojiCol, isShoji), vec3<f32>(0.12, 0.07, 0.04), isBeam);' +
    'n = normalize(n + vec3<f32>((gMicro - 0.5) * 0.16, 0.0, (gFine - 0.5) * 0.14));} else if (matIdB > 4.5) {let isConifB = (matIdB > 5.3);let coarseCell = floor(hp * vec3<f32>(2.4, 2.8, 2.4));' +
    'let cellTone = hash21(coarseCell.xz + vec2<f32>(coarseCell.y * 7.1, 2.3));let clumpShade = smoothstep(0.15, 0.88, cellTone * 0.65 + fbm(hp.xz * 1.6 + hp.y * 1.4) * 0.35);' +
    'let broadCol = mix(vec3<f32>(0.018, 0.052, 0.022), mix(vec3<f32>(0.055, 0.155, 0.052), vec3<f32>(0.16, 0.29, 0.08), clumpShade), clumpShade);let conifCol = mix(vec3<f32>(0.010, 0.036, 0.024), mix(vec3<f32>(0.028, 0.095, 0.058), vec3<f32>(0.075, 0.18, 0.095), clumpShade), clumpShade);' +
    'alb = select(broadCol, conifCol, isConifB);if (isSpringS && !isConifB) { alb = mix(alb, vec3<f32>(0.88, 0.62, 0.74), smoothstep(0.52, 0.84, cellTone) * 0.82);' +
    ' }else if (isAutumnS && !isConifB) { alb = mix(vec3<f32>(0.24, 0.07, 0.02), mix(vec3<f32>(0.68, 0.22, 0.04), vec3<f32>(0.84, 0.52, 0.07), clumpShade), clumpShade);' +
    ' }else if (isWinterS) { alb = mix(select(mix(vec3<f32>(0.11, 0.09, 0.07), vec3<f32>(0.23, 0.19, 0.16), cellTone), conifCol * 0.85, isConifB), vec3<f32>(0.93, 0.96, 0.99), smoothstep(0.32, 0.78, n.y + (cellTone - 0.45) * 0.38) * 0.90);' +
    ' }} else if (matIdB > 1.5 && matIdB < 2.5) {let vorStone = voronoiRockBlock(hp.xz * vec2<f32>(1.45, 1.85) + vec2<f32>(gLow * 0.65, gMed * 0.55));let crevice = smoothstep(0.11, 0.0, vorStone.y);' +
    'let agg = gFine * 0.55 + gMicro * 0.45;let baseStone = mix(vec3<f32>(0.22, 0.21, 0.19), vec3<f32>(0.40, 0.38, 0.34), agg * 0.65 + vorStone.x * 0.35);let soilPatch = smoothstep(0.42, 0.78, fbm(hp.xz * 1.9 + 2.1)) * 0.72;' +
    'let dirtCol = mix(vec3<f32>(0.14, 0.11, 0.07), vec3<f32>(0.24, 0.19, 0.12), gFine);var bankSurf = mix(baseStone, dirtCol, soilPatch) * (1.0 - crevice * 0.58);' +
    'let mossMask = clamp(crevice * smoothstep(0.24, 0.68, fbm(hp.xz * 2.8)) * 1.35 + smoothstep(0.58, 0.86, gLow) * 0.48, 0.0, 0.95);let mossCol = select(mix(vec3<f32>(0.06, 0.18, 0.04), vec3<f32>(0.16, 0.30, 0.06), gFine), vec3<f32>(0.34, 0.26, 0.10), isAutumnS || isWinterS);' +
    'alb = mix(bankSurf, mossCol, mossMask);if (isWinterS) { alb = mix(alb, vec3<f32>(0.94, 0.97, 1.0), smoothstep(0.15, 0.55, gLow + n.y * 0.45) * 0.94); }' +
    'n = normalize(n + vec3<f32>((gMicro - 0.5) * 0.32 + (gMed - 0.5) * 0.24, 0.0, (gFine - 0.5) * 0.28 - crevice * 0.22));roughSpec = 0.12;} else {let fzAt = pondFarBankZ(hp.x);' +
    'let isMountainForest = (hp.z > fzAt + 1.5 || abs(hp.x) > 10.5);let coniferSpire = ridgedFbm(vec2<f32>(hp.x * 1.15, hp.y * 0.28 + hp.z * 0.18));let broadSoft = fbm(vec2<f32>(hp.x * 0.42 + 1.7, hp.y * 0.48 + hp.z * 0.25));' +
    'let foliageMicro = fbm(hp.xz * 2.4 + hp.y * 1.8) * 0.6 + gFine * 0.4;let treeClump = clamp(broadSoft * 0.55 + coniferSpire * 0.28 + foliageMicro * 0.17, 0.0, 1.0);' +
    'let grassN = fbm(hp.xz * 2.6) * 0.45 + gFine * 0.35 + gMicro * 0.20;var grassCol = mix(vec3<f32>(0.032, 0.095, 0.028), vec3<f32>(0.118, 0.245, 0.056), select(grassN, treeClump, isMountainForest));' +
    'let cedarStand = select(0.0, smoothstep(0.42, 0.72, fbm(vec2<f32>(hp.x * 0.14 + 2.4, hp.z * 0.05))), isMountainForest);if (isMountainForest) {let cedarVertical = 0.72 + 0.38 * ridgedFbm(vec2<f32>(hp.x * 2.6, hp.y * 0.35 + hp.z * 0.22));' +
    'let cedarCol = mix(vec3<f32>(0.018, 0.062, 0.032), vec3<f32>(0.054, 0.135, 0.055), treeClump) * cedarVertical;grassCol = mix(grassCol, cedarCol, cedarStand * 0.72);' +
    '} else {let dryPatch = smoothstep(0.46, 0.82, fbm(hp.xz * 1.4 + 4.2));grassCol = mix(grassCol, vec3<f32>(0.28, 0.25, 0.12), dryPatch * 0.45);}if (isSpringS) {' +
    'let freshGreen = mix(grassCol, vec3<f32>(0.24, 0.42, 0.08), smoothstep(0.32, 0.64, foliageMicro) * (1.0 - cedarStand * 0.85) * 0.75);let sakuraPatch = smoothstep(0.45, 0.66, broadSoft) * (1.0 - cedarStand * 0.90);' +
    'grassCol = mix(freshGreen, vec3<f32>(0.95, 0.78, 0.85), sakuraPatch * 0.88);}else if (isAutumnS) {let autMidG = mix(vec3<f32>(0.72, 0.28, 0.04), vec3<f32>(0.85, 0.52, 0.07), treeClump);' +
    'grassCol = mix(vec3<f32>(0.36, 0.12, 0.03), autMidG, treeClump);}else if (isWinterS) { grassCol = mix(vec3<f32>(0.24, 0.26, 0.30), vec3<f32>(0.94, 0.97, 1.0), smoothstep(0.18, 0.62, treeClump + n.y * 0.25) * 0.92);' +
    ' }alb = grassCol;let mtnBumpN = vec3<f32>((coniferSpire - 0.5) * 0.55 + (foliageMicro - 0.5) * 0.32, 0.0, (broadSoft - 0.5) * 0.48 + (gFine - 0.5) * 0.26);' +
    'n = normalize(n + select(vec3<f32>((gMicro - 0.5) * 0.24, 0.0, (gFine - 0.5) * 0.24), mtnBumpN, isMountainForest));}let bladeEdge = (gMicro - 0.5) * 0.065 + (gFine - 0.5) * 0.045;' +
    'let wetRim = max(smoothstep(0.16 + bladeEdge, -0.02, hp.y - fwWaterLevel), smoothstep(0.10, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * 0.75);alb = mix(alb, alb * vec3<f32>(0.34, 0.36, 0.30), wetRim * 0.82);' +
    'let isFarMtnB = (tHitB > select(55.0, 22.0, u.u_spotParams[2].z > 0.5));let ao = select(calcPondAO(hp, n), clamp(0.62 + 0.38 * n.y, 0.32, 1.0), isFarMtnB);let shdPond = select(calcPondShadow(hp + n * 0.04, sunDir), 0.52 + 0.48 * max(dot(n, sunDir), 0.0), isFarMtnB);let nDotS = max(dot(n, sunDir), 0.0);let skyZenithTint = select(vec3<f32>(0.32, 0.44, 0.56), vec3<f32>(0.28, 0.42, 0.62), isWinterS || isSummerS);' +
    'let skyFillP = mix(vec3<f32>(0.30, 0.38, 0.36), horSky * 0.72 + skyZenithTint * 0.38, 0.5 + 0.5 * n.y);let waterBounceP = vec3<f32>(0.09, 0.22, 0.15) * clamp(-n.y, 0.0, 1.0) * smoothstep(16.0, 0.0, hp.y) * (1.0 - badSky * 0.6);' +
    'let seasonSssK = select(select(select(0.32, 0.36, isAutumnS), 0.04, isWinterS), 0.26, isSummerS);let leafSss = select(0.0, (seasonSssK + pow(max(0.0, dot(dir, sunDir)), 2.4) * 0.52) * (1.0 - badSky * 0.7), hp.z > pondFarBankZ(hp.x));' +
    'let contrastK = select(select(0.62, 0.72, isSummerS), 0.58, isWinterS);let sunExposureP = nDotS * (0.20 + 0.80 * shdPond);let directSunP = sunCol * (sunExposureP + leafSss) * contrastK;' +
    'let roughEffP = mix(0.84, 0.06, wetRim);let specP = ggxPondSpec(n, -dir, sunDir, roughEffP, mix(0.03, 0.024, wetRim)) * (0.24 + 0.76 * shdPond) * (1.0 - badSky * 0.82) * 0.68;' +
    'let fresP = (0.02 + 0.98 * pow(clamp(1.0 - max(dot(n, -dir), 0.0), 0.0, 1.0), 4.8)) * wetRim * 0.58 * lScaleB;var envReflP = vec3<f32>(0.0);if (wetRim > 0.0) { envReflP = getUnifiedSky(reflect(dir, n), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y); }' +
    'let lit = alb * (skyFillP + waterBounceP + directSunP) * ao * lScaleB + sunCol * specP * lScaleB + envReflP * fresP;let valleyMist = exp(-max(0.0, hp.y) * 0.20) * smoothstep(55.0, 240.0, tHitB) * select(select(0.18, 0.12, isSummerS), 0.54, u.u_timeMode > 0.5 && u.u_timeMode < 1.5);' +
    'let aerialDensity = select(0.0022, 0.0017, isAutumnS || isWinterS) + u.u_weatherA.z * 0.032 + u.u_weatherA.y * 0.006;let atmTrans = exp(-max(0.0, tHitB - 48.0) * aerialDensity) * (1.0 - valleyMist * 0.52);' +
    'let shadowAerialBlue = select(select(vec3<f32>(0.28, 0.44, 0.66), vec3<f32>(0.34, 0.46, 0.68), isWinterS), vec3<f32>(0.015, 0.026, 0.052) * lScaleB, u.u_timeMode > 2.5);' +
    'let warmAerial = select(horSky * 0.92, horSky * 0.96 + vec3<f32>(0.08, 0.04, 0.0), isSpringS || isAutumnS);let hazeColP = mix(shadowAerialBlue, warmAerial, clamp(sunExposureP * 0.54 + badSky * 0.45 + valleyMist * 0.40, 0.0, 1.0));' +
    'col = mix(hazeColP, lit, clamp(atmTrans, 0.14, 1.0));}if (hitWaterB && (!hitTerrainB || tWaterB < tHitB)) {let pw = ori + dir * tWaterB;let waterDepth = max(0.015, fwWaterLevel - getPondBedY(pw.xz));' +
    'let wnBase = getBrookWaterNormal(pw.xz, u.u_time);let szRefl = pondShoreZ(pw.x);let dFromNear = pw.z - szRefl;let laneWRefl = 1.65 + clamp(dFromNear * 0.16, 0.0, 3.2);' +
    'let sideMaskR = smoothstep(laneWRefl, laneWRefl + 1.8, abs(pw.x - (u.u_lightA.x * 1.8) * 0.35 - sin(pw.z * 0.12) * 1.4));let bWindSpd = clamp((u.u_waveAmp - 0.10) / 0.90, 0.0, 1.0);' +
    'var stemWave = vec2<f32>(0.0);let riseGrid = pw.xz * 0.22;let riseId = floor(riseGrid);let riseRnd = hash21(riseId + vec2<f32>(5.3, 9.1));let riseThreshB = select(select(0.72, 0.62, u.u_timeMode > 0.5 && u.u_timeMode < 2.5), 0.93, badSky > 0.55 || bWindSpd > 0.68);' +
    'if (riseRnd > riseThreshB) {let riseAge = fract(u.u_time * 0.28 + riseRnd * 13.0);let riseOff = (vec2<f32>(hash21(riseId + 1.2), hash21(riseId + 4.8)) - 0.5) * 0.55;' +
    'let rDist = length(fract(riseGrid) - 0.5 - riseOff);let rRad = riseAge * 0.42;let rRing = cos((rDist - rRad) * 75.0) * smoothstep(0.055, 0.0, abs(rDist - rRad)) * smoothstep(0.0, 0.12, riseAge) * (1.0 - riseAge);' +
    'stemWave = stemWave + normalize(fract(riseGrid) - 0.5 - riseOff + vec2<f32>(1e-4)) * rRing * 0.022;}let wn = normalize(wnBase + vec3<f32>(stemWave.x, 0.0, stemWave.y));' +
    'let refrRay = refract(dir, wn, 0.75);var bedAlbedo = vec3<f32>(0.20, 0.22, 0.16) * lScaleB;if (tWaterB < 38.0 && waterDepth < 1.5) {let bedP = pw.xz + refrRay.xz * (waterDepth / max(0.25, -refrRay.y));' +
    'let bedNoise = fbm(bedP * 1.8) * 0.6 + noise(bedP * 8.5) * 0.4;let pebCell = bedP * 7.5; let pebId = floor(pebCell); let pebRnd = hash21(pebId);let pebOff = fract(pebCell) - 0.5 - (vec2<f32>(hash21(pebId + 1.9), hash21(pebId + 5.3)) - 0.5) * 0.45;' +
    'let pebbleDot = smoothstep(0.32, 0.12, length(pebOff * vec2<f32>(1.15, 0.95))) * step(0.62, pebRnd);bedAlbedo = mix(vec3<f32>(0.18, 0.22, 0.16), vec3<f32>(0.34, 0.32, 0.24), bedNoise);' +
    'bedAlbedo = mix(bedAlbedo, mix(vec3<f32>(0.24, 0.26, 0.28), vec3<f32>(0.48, 0.46, 0.42), fract(pebRnd * 13.7)), pebbleDot * 0.78);let caustDistortB = 3.2 + bWindSpd * 3.8;' +
    'let cUv1 = bedP * 2.4 + wn.xz * caustDistortB + vec2<f32>(u.u_time * 0.18, -u.u_time * 0.14);let cUv2 = OCT_ROT * bedP * 3.1 - wn.xz * (caustDistortB * 0.88) + vec2<f32>(-u.u_time * 0.15, u.u_time * 0.19);' +
    'let cCore1 = 1.0 - abs(noise(cUv1) * 2.0 - 1.0);let cCore2 = 1.0 - abs(noise(cUv2) * 2.0 - 1.0);' +
    'let caustValB = pow(max(0.0, clamp(cCore1 * cCore2, 0.0, 1.0)), 3.2) * exp(-waterDepth * 2.6) * (1.0 - badSky * 0.85);' +
    'let caustRgbB = vec3<f32>(caustValB * 0.92, caustValB, caustValB * 1.06);' +
    'bedAlbedo = (bedAlbedo + sunCol * vec3<f32>(0.42, 0.62, 0.38) * caustRgbB * 0.48) * lScaleB;}let muddyB = clamp(u.u_weatherA.y * 0.65 + u.u_weatherA.w * 0.45 + max(0.0, (u.u_waveAmp - 0.65) * 0.55), 0.0, 1.0);' +
    'let clearPondCol = select(vec3<f32>(0.022, 0.068, 0.072), vec3<f32>(0.006, 0.018, 0.024), u.u_timeMode > 2.5) * lScaleB;let turbidPondCol = select(vec3<f32>(0.18, 0.14, 0.08), vec3<f32>(0.04, 0.03, 0.02), u.u_timeMode > 2.5) * lScaleB;' +
    'let deepPondCol = mix(clearPondCol, turbidPondCol, muddyB * 0.88);let polCutB = clamp(u.u_polarized, 0.0, 1.0);let absorb = exp(-vec3<f32>(1.45, 0.72, 0.65) * waterDepth * mix(2.8, 1.85, polCutB));' +
    'let clearTrans = exp(-waterDepth * mix(3.8, 2.2, polCutB)) * (1.0 - muddyB * 0.78);var bodyWater = mix(deepPondCol, bedAlbedo * absorb, clamp(clearTrans, 0.0, 0.88));' +
    'let reflDir = reflect(dir, wn);let reflCol = traceMirrorReflection(pw, reflDir, wn, sunDir, sunCol, horSky, badSky, lScaleB, bWindSpd, isSpringS, isAutumnS, isWinterS);' +
    'let shoreShadowW = calcPondShadow(pw + vec3<f32>(0.0, 0.04, 0.0), sunDir);let shoreContactAo = 1.0 - exp(-waterDepth * 6.5) * 0.44;bodyWater = bodyWater * (0.36 + 0.64 * shoreShadowW) * shoreContactAo;' +
    'let cosT = max(dot(wn, -dir), 0.0);let rawFres = 0.11 + 0.89 * pow(max(0.0, 1.0 - cosT), 2.5);let polGrazingKeep = mix(0.66, 0.98, smoothstep(0.65, 0.10, cosT));' +
    'let fres = rawFres * mix(0.98, polGrazingKeep, polCutB);var waterCol = mix(bodyWater, reflCol * 1.06, clamp(fres, 0.0, 0.96));let distRoughW = clamp(0.022 + (1.0 - exp(-tWaterB * 0.012)) * 0.12, 0.018, 0.18);' +
    'let halfSunW = normalize(sunDir - dir);let gAw = noise(OCT_ROT * pw.xz * 12.0 + vec2<f32>(u.u_time * 0.65, -u.u_time * 0.52));let gBw = noise(OCT_ROT * OCT_ROT * pw.xz * 19.0 + vec2<f32>(-u.u_time * 0.58, u.u_time * 0.72));' +
    'let facetPopW = smoothstep(0.70, 0.96, gAw * gBw * 1.72) * exp(-tWaterB * 0.016) * (0.35 + 0.65 * bWindSpd);let pathAlignW = max(dot(wn, halfSunW), 0.0);' +
    'let diamondSparkW = pow(max(0.0, facetPopW), 2.8) * pow(max(0.0, pathAlignW), 85.0) * 0.65 + pow(max(0.0, facetPopW), 3.6) * pow(max(0.0, pathAlignW), 28.0) * 0.14;' +
    'let pondBrdf = ggxPondSpec(wn, -dir, sunDir, distRoughW, 0.020) * 0.22 + pow(max(0.0, pathAlignW), 520.0) * (0.45 + facetPopW * 0.95) + diamondSparkW;' +
    'waterCol = waterCol + sunCol * shoreShadowW * pondBrdf * (1.0 - badSky * 0.92) * (1.0 - clamp(u.u_weatherA.z, 0.0, 1.0) * 0.95) * mix(0.68, 0.12, polCutB);' +
    'if (tWaterB < 52.0) {let wSignB3 = select(sign(u.u_weatherB.y), 1.0, u.u_weatherB.y == 0.0);let streamBand = smoothstep(0.36, 0.74, fbm(vec2<f32>(pw.x * 0.14 + sin(pw.z * 0.18) * 0.8, pw.z * 0.22 + u.u_time * 0.02)));' +
    'let lfUvB = vec2<f32>((pw.x + u.u_time * (0.12 + abs(u.u_weatherB.y) * 0.02) * wSignB3) * 3.4, (pw.z + u.u_time * 0.14 + sin(pw.x * 0.6 + u.u_time * 0.4) * 0.3) * 3.4);' +
    'let lfIdB = floor(lfUvB); let lfFB = fract(lfUvB) - 0.5;let lfRndB = hash21(lfIdB + vec2<f32>(3.7, 7.9));let stormDriftAmt = clamp(u.u_weatherA.w + max(0.0, u.u_waveAmp - 0.75) * 0.8, 0.0, 1.0);' +
    'let densThresh = select(select(0.84, 0.38, isSpringS), 0.44, isAutumnS) - streamBand * 0.22 - stormDriftAmt * 0.18;if (lfRndB > densThresh) {let dLfB = lfFB - (vec2<f32>(hash21(lfIdB + 1.5), hash21(lfIdB + 6.1)) - 0.5) * 0.56;' +
    'let angB = u.u_time * 0.8 + lfRndB * 12.0;let rLfB = vec2<f32>(dLfB.x * cos(angB) - dLfB.y * sin(angB), dLfB.x * sin(angB) + dLfB.y * cos(angB)) * select(vec2<f32>(1.0, 1.55), vec2<f32>(0.36, 3.6), stormDriftAmt > 0.35 && fract(lfRndB * 29.0) > 0.62);' +
    'if (length(rLfB) < 0.145) {let isTwig = (stormDriftAmt > 0.35 && fract(lfRndB * 29.0) > 0.62);let leafColB = select(select(select(select(vec3<f32>(0.18, 0.42, 0.12), vec3<f32>(0.98, 0.84, 0.90), isSpringS), mix(vec3<f32>(0.84, 0.22, 0.05), vec3<f32>(0.94, 0.64, 0.10), fract(lfRndB * 19.0)), isAutumnS), vec3<f32>(0.34, 0.24, 0.12), isWinterS), vec3<f32>(0.19, 0.13, 0.08), isTwig);' +
    'waterCol = mix(waterCol, leafColB * lScaleB, 0.94 * exp(-tWaterB * 0.022));}}}let waterMist = select(0.0, smoothstep(10.0, 46.0, tWaterB) * 0.45, u.u_timeMode > 0.5 && u.u_timeMode < 1.5);' +
    'col = mix(horSky, mix(waterCol, horSky * 0.96, waterMist), exp(-max(0.0, tWaterB - 38.0) * (0.005 + u.u_weatherA.z * 0.045)));}let maxRayTB = min(select(102.0, tHitB, hitTerrainB), select(102.0, tWaterB, hitWaterB));' +
    'if (hlPower > 0.01 && maxRayTB < 96.0) {let spotB = smoothstep(0.88, 0.992, dot(dir, hlAim));col = col + hlCol * 0.38 * spotB * exp(-maxRayTB * 0.022);' +
    '}if (u.u_weatherA.z > 0.04 && u.u_weatherA.z <= 1.25) {let mistB = smoothstep(0.45, -0.1, dir.y) * (0.35 + 0.35 * fbm(vec2<f32>(sp.x * 2.5 + u.u_time * 0.05, dir.y * 8.0))) * clamp(u.u_weatherA.z, 0.0, 1.0);' +
    'col = mix(col, horSky, clamp(mistB, 0.0, 0.78));}}if (u.u_timeMode > 2.5) {for (var fi: i32 = 0; fi < 8; fi = fi + 1) {let ff = f32(fi);let fx = sin(u.u_time * (0.28 + ff * 0.07) + ff * 2.1) * 0.85;' +
    'let fy = 0.18 + sin(u.u_time * (0.45 + ff * 0.09) + ff * 3.7) * 0.14;let dF = length(vec2<f32>(wSpX - fx, dir.y - fy));let pulse = 0.45 + 0.55 * sin(u.u_time * 2.4 + ff * 4.3);' +
    'col = col + vec3<f32>(0.78, 1.0, 0.36) * exp(-dF * 58.0) * pulse * 1.45;}}let maxSolidT = select(80.0, tHitB, hitTerrainB);if (u.u_weatherA.y > 0.05) {' +
    'let rainAmtSq = clamp(u.u_weatherA.y, 0.0, 2.0);let rColSq = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rColSq * 0.85, clamp(squallBand * rainAmtSq * 0.34, 0.0, 0.48));}let sunGlareB = pow(max(dot(dir, sunDir), 0.0), 5.5) * (1.0 - badSky * 0.85) * select(select(0.09, 0.14, isSpringS || isAutumnS), 0.18, u.u_timeMode > 0.5 && u.u_timeMode < 2.5);' +
    'col = max(col + sunCol * sunGlareB, vec3<f32>(0.0));return vec4<f32>(col, solidHitDist);}';

  /* ==========================================================================
   * 4-D. SPOT 8（秘境渓谷・深淵急流）専用 Stage ① 背景＆水面 (fs_main)
   *      原本 SPOT8_abyss08.txt から目安棒を完全削除し極限GPU軽量化を適用
   *      ・川底/流心は 512×512 事前ベイク (u_bakeTex: 16bit高さ+中心線B)
   *      ・岩飛沫40ステップ→4枚Z平面 / riverStoneLayer 2×2 & 1パス化 / 反射単発投影
   *      ・地形レイマーチ 76 ステップ / 38m 距離カリング / 波高完全連動
   * ========================================================================== */
  var SPOT8_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 8.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;@group(0) @binding(3) var u_bakeTex: texture_2d<f32>;' +
    '@group(1) @binding(0) var u_geoTex: texture_2d<f32>;' + // 地形・岩までの距離 (abyssGeo)
    '@group(1) @binding(1) var u_rockTex: texture_2d<f32>;' + // 水面の高さでの岩までの距離 (事前計算)
    '@group(2) @binding(0) var u_stA: texture_2d<f32>;@group(2) @binding(1) var u_stB: texture_2d<f32>;@group(2) @binding(2) var u_stC: texture_2d<f32>;' + // 動かない部分の保存画像
    '@group(0) @binding(4) var u_linSamp: sampler;struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
    'var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));' +
    'let p = pts[vid]; var out: VsOut;out.pos = vec4<f32>(p, 0.0, 1.0); out.v_uv = p * 0.5 + 0.5; return out;}const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123); }fn noise(p: vec2<f32>) -> f32 { return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).r;' +
    ' }fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.0009765625, 0.0).rg;let p2 = OCT_ROT * p; let p3 = OCT_ROT * p2;' +
    'return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.0009765625, 0.0).rg;' +
    'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0); let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0); let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);' +
    'return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 { let q = abs(p) - b; return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);' +
    ' }fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 { return sdBox3(p, b) - r; }fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 { let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);' +
    ' return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0))); }fn applySkyLightning(skyIn: vec3<f32>, dir: vec3<f32>, wSpX: f32, time: f32, isMagma: bool) -> vec3<f32> {' +
    'var sky = skyIn;if (dir.y <= -0.01) { return sky; }let ltSlot = floor(time * 0.25);let ltPhase = fract(time * 0.25);let ltRnd = hash21(vec2<f32>(ltSlot, 19.7));' +
    'if (ltRnd > 0.38 && ltPhase < 0.14) {let subT = ltPhase / 0.14;let stroke1 = exp(-pow(abs((subT - 0.12) * 14.0), 2.0));let stroke2 = exp(-pow(abs((subT - 0.48) * 11.0), 2.0)) * 0.85;' +
    'let stroke3 = exp(-pow(abs((subT - 0.78) * 16.0), 2.0)) * 0.45;let ltPulse = clamp(stroke1 + stroke2 + stroke3, 0.0, 1.35);let strikeX = (hash21(vec2<f32>(ltSlot, 43.1)) - 0.5) * 1.35;' +
    'let boltCoreCol = select(vec3<f32>(0.82, 0.92, 1.0), vec3<f32>(1.0, 0.94, 0.86), isMagma);let sheetGlowCol = select(vec3<f32>(0.42, 0.64, 0.96), vec3<f32>(0.86, 0.48, 0.24), isMagma);' +
    'let cloudFlash = exp(-length(vec2<f32>((wSpX - strikeX) * 0.75, (dir.y - 0.26) * 2.2)) * 2.1) * smoothstep(-0.01, 0.12, dir.y);sky = sky + sheetGlowCol * cloudFlash * ltPulse * 0.95;' +
    'if (ltRnd > 0.62 && dir.y < 0.34) {let zig1 = sin(dir.y * 42.0 + ltSlot * 7.3) * 0.028 + sin(dir.y * 115.0 + ltSlot * 19.1) * 0.011;let boltX = strikeX + (0.34 - dir.y) * 0.22 + zig1;' +
    'let dBolt = abs(wSpX - boltX);let boltLine = (smoothstep(0.0055, 0.0006, dBolt) * 1.8 + exp(-dBolt * 95.0) * 0.55) * smoothstep(0.34, 0.24, dir.y);let branchY = 0.21;' +
    'let bMask = step(dir.y, branchY) * smoothstep(0.04, branchY, dir.y);let branchX = boltX + (branchY - dir.y) * 0.68 + sin(dir.y * 85.0 + ltSlot) * 0.012;' +
    'let dBranch = abs(wSpX - branchX);let branchLine = (smoothstep(0.0032, 0.0004, dBranch) * 1.1 + exp(-dBranch * 130.0) * 0.32) * bMask;sky = sky + boltCoreCol * (boltLine + branchLine) * ltPulse;' +
    '}}return sky;}fn riverStoneLayer(x: vec2<f32>, occThresh: f32, radMin: f32, radMax: f32, twist: f32, outShd: ptr<function, f32>) -> vec4<f32> {let n = floor(x);' +
    ' let f = fract(x);var d1 = 8.0; var d2 = 8.0; var bestId = 0.0; var bestG = vec2<f32>(0.0, 0.0); var bestVec = vec2<f32>(0.0, 0.0);for (var jy: i32 = -1;' +
    ' jy < 2; jy = jy + 1) {for (var jx: i32 = -1; jx < 2; jx = jx + 1) {let g = vec2<f32>(f32(jx), f32(jy));let cId = n + g;' +
    'let o = vec2<f32>(hash21(cId + vec2<f32>(5.3, 8.2)), hash21(cId + vec2<f32>(11.4, 2.9))) * 0.78 + vec2<f32>(0.11, 0.11);let r = g + o - f;let d = dot(r, r);' +
    'if (d < d1) { d2 = d1; d1 = d; bestG = cId; bestVec = r; }else if (d < d2) { d2 = d; }}}let edgeGap = sqrt(max(0.0, d2)) - sqrt(max(0.0, d1));' +
    'bestId = hash21(bestG + vec2<f32>(1.7 + twist, 3.1 - twist));let crackShd = smoothstep(0.02, 0.18, edgeGap);let rockMask = step(occThresh, bestId);*outShd = mix(0.28, 1.0, crackShd);let facetTiltx = (hash21(bestG + vec2<f32>(3.1, 7.7)) - 0.5) * 0.85;' +
    'let facetTilty = (hash21(bestG + vec2<f32>(9.2, 4.4)) - 0.5) * 0.85;let domeVal = clamp(0.45 + 0.55 * crackShd - (bestVec.x * facetTiltx + bestVec.y * facetTilty) * 0.35, 0.0, 1.0);' +
    'return vec4<f32>(rockMask * smoothstep(0.015, 0.09, edgeGap), bestId + floor(clamp(domeVal, 0.0, 0.99) * 16.0), bestVec.x * 0.9 + facetTiltx, bestVec.y * 0.9 + facetTilty);' +
    '}fn abyssCenterX(z: f32) -> f32 {let bv = clamp(sqrt(clamp((z + 10.0) / 180.0, 0.0, 1.0)), 0.001, 0.999);let c = textureSampleLevel(u_bakeTex, u_linSamp, vec2<f32>(0.5, bv), 0.0).ba;return (c.x * 0.99610895 + c.y * 0.00389105) * 40.0 - 20.0;' +
    '}fn getAbyssBedY(xz: vec2<f32>) -> f32 {let bu = clamp(0.5 + 0.5 * xz.x / (30.0 + 0.8 * abs(xz.x)), 0.001, 0.999);let bv = clamp(sqrt(clamp((xz.y + 10.0) / 180.0, 0.0, 1.0)), 0.001, 0.999);let b = textureSampleLevel(u_bakeTex, u_linSamp, vec2<f32>(bu, bv), 0.0);' +
    'let hNorm = b.r * 0.99610895 + b.g * 0.00389105;return hNorm * 40.0 - 6.0;}fn sdRiverBoulder(p: vec3<f32>, c: vec3<f32>, r: vec3<f32>, seed: f32) -> f32 {' +
    'let q = (p - c) / r;let lq = length(q);if (lq > 1.55) { return (lq - 1.2) * min(r.x, min(r.y, r.z)); }let wear = fbm(p.xz * 0.45 + vec2<f32>(seed, seed * 1.9)) * 0.22;' +
    'let crack = pow(max(0.0, 1.0 - abs(noise(p.xz * 1.4 + p.y * 1.1 + seed) * 2.0 - 1.0)), 6.0) * 0.06;return (lq - 1.0 - wear + crack) * min(r.x, min(r.y, r.z)) * 0.74;' +
    '}fn mapRocksOnly(p: vec3<f32>) -> f32 {if (p.z < 11.5 || p.z > 44.5 || p.y < -1.5 || p.y > 5.4 || p.x < -39.5 || p.x > 17.5) { return 99.0; }var dMin = 99.0;' +
    'if (dot(p - vec3<f32>(-6.8, 0.35, 16.2), p - vec3<f32>(-6.8, 0.35, 16.2)) < 28.0) { dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(-6.8, 0.35, 16.2), vec3<f32>(3.4, 1.8, 2.8), 1.3));' +
    ' }if (dot(p - vec3<f32>(10.8, 0.92, 22.2), p - vec3<f32>(10.8, 0.92, 22.2)) < 52.0) { dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(10.8, 0.92, 22.2), vec3<f32>(4.6, 2.7, 3.7), 3.7));' +
    ' }if (dot(p - vec3<f32>(-31.5, 1.35, 36.0), p - vec3<f32>(-31.5, 1.35, 36.0)) < 76.0) { dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(-31.5, 1.35, 36.0), vec3<f32>(5.6, 3.4, 4.6), 5.2));' +
    ' }if (dot(p - vec3<f32>(-8.2, 1.12, 37.5), p - vec3<f32>(-8.2, 1.12, 37.5)) < 58.0) { dMin = min(dMin, sdRiverBoulder(p, vec3<f32>(-8.2, 1.12, 37.5), vec3<f32>(4.9, 2.8, 3.9), 7.1));' +
    ' }return dMin;}' +
    'fn rockFlat(p: vec2<f32>) -> f32 {if (textureDimensions(u_rockTex).x < 2u) { return mapRocksOnly(vec3<f32>(p.x, 0.15, p.y)); }' +
    'if (p.x < -39.5 || p.x > 17.5 || p.y < 11.5 || p.y > 44.5) { return 99.0; }let c = textureSampleLevel(u_rockTex, u_linSamp, vec2<f32>((p.x + 39.5) / 57.0, (p.y - 11.5) / 33.0), 0.0).rg;' +
    'return (c.x * 0.99610895 + c.y * 0.00389105) * 10.0 - 2.0;}' +
    'fn mapAbyssScene(p: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;let gY = getAbyssBedY(p.xz);var dBest = (p.y - gY) * 0.54;' +
    'if (p.y > 0.35) { *matId = 2.0; }let dBoulders = mapRocksOnly(p);if (dBoulders < dBest) { dBest = dBoulders; *matId = 3.0; }return dBest;}' +
    // 距離画像の値を、網目の粗さぶんだけ実際の地面・岩の面へ寄せる
    'fn refineAbyssGround(ori: vec3<f32>, dir: vec3<f32>, t0: f32) -> f32 {let e = 0.10 + t0 * 0.012;var a = t0 - e; var b = t0 + e;var pa = ori + dir * a; var pb = ori + dir * b;' +
    'var fa = pa.y - getAbyssBedY(pa.xz); var fb = pb.y - getAbyssBedY(pb.xz);if (fa <= 0.0 || fb >= 0.0) { return t0; }for (var i: i32 = 0; i < 2; i = i + 1) {let m = a + (b - a) * fa / (fa - fb);let pm = ori + dir * m;' +
    'let fm = pm.y - getAbyssBedY(pm.xz);if (fm > 0.0) { a = m; fa = fm; } else { b = m; fb = fm; }}return a + (b - a) * fa / max(0.00001, fa - fb);}' +
    'fn refineAbyssRock(ori: vec3<f32>, dir: vec3<f32>, t0: f32) -> f32 {var t = t0 - 0.12;for (var i: i32 = 0; i < 4; i = i + 1) { t = t + clamp(mapRocksOnly(ori + dir * t), -0.25, 0.25); }' +
    'return clamp(t, t0 - 0.5, t0 + 0.35);}' +
    'fn calcAbyssNormal(p: vec3<f32>) -> vec3<f32> {' +
    'if (p.z >= 11.5 && p.z <= 44.5 && p.y >= -1.5 && p.y <= 5.4 && p.x >= -39.5 && p.x <= 17.5) {var m = 0.0; let d0 = mapAbyssScene(p, &m); let e = vec2<f32>(0.032, 0.0);' +
    'return normalize(vec3<f32>(mapAbyssScene(p + e.xyy, &m) - d0, 0.032, mapAbyssScene(p + e.yyx, &m) - d0));}let ep = 0.22;let hx = getAbyssBedY(p.xz + vec2<f32>(ep, 0.0)) - getAbyssBedY(p.xz - vec2<f32>(ep, 0.0));' +
    'let hz = getAbyssBedY(p.xz + vec2<f32>(0.0, ep)) - getAbyssBedY(p.xz - vec2<f32>(0.0, ep));return normalize(vec3<f32>(-hx, 2.0 * ep, -hz));}fn calcAbyssAO(p: vec3<f32>, n: vec3<f32>) -> f32 {' +
    'var occ = 0.0; var sca = 1.0; var m = 0.0;for (var i: i32 = 1; i <= 3; i = i + 1) {let hr = 0.14 + 0.32 * f32(i);occ = occ + max(0.0, hr - mapAbyssScene(p + n * hr, &m)) * sca * 0.85;' +
    'sca = sca * 0.65;}return clamp(1.0 - occ, 0.22, 1.0);}fn calcAbyssShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {var res = 1.0; var t = 0.24; var m = 0.0;' +
    'for (var i: i32 = 0; i < 6; i = i + 1) {let h = mapAbyssScene(ro + rd * t, &m);res = min(res, 3.2 * h / t);t = t + clamp(h, 0.28, 1.25);if (res < 0.12 || t > 8.5) {' +
    ' break; }}return clamp(0.46 + 0.54 * res, 0.46, 1.0);}fn calcStreamCloudShadow(p: vec3<f32>, sunDir: vec3<f32>, time: f32, windX: f32, badSky: f32) -> f32 {' +
    'let skyProj = p.xz + sunDir.xz * (360.0 / max(0.22, sunDir.y));let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cUv = skyProj * 0.00095 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
    'let clDen = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;let clCov = smoothstep(mix(0.46, 0.14, badSky), mix(0.82, 0.52, badSky), clDen);' +
    'return clamp(1.0 - clCov * 0.54, 0.42, 1.0);}fn getAbyssStreamUV(xz: vec2<f32>) -> vec2<f32> {let cx = abyssCenterX(xz.y);let dCxDz = (abyssCenterX(xz.y + 0.6) - abyssCenterX(xz.y - 0.6)) / 1.2;' +
    'let latOffset = xz.x - cx;let vConverge = abs(latOffset) * 0.24;let coreVel = mix(0.58, 1.36, smoothstep(9.2, 0.6, abs(latOffset)));let dR = rockFlat(vec2<f32>(xz.x, xz.y));' +
    'var rockDeflect = vec2<f32>(0.0);if (dR < 3.5) {let gx = rockFlat(vec2<f32>(xz.x + 0.35, xz.y)) - rockFlat(vec2<f32>(xz.x - 0.35, xz.y));' +
    'let gz = rockFlat(vec2<f32>(xz.x, xz.y + 0.35)) - rockFlat(vec2<f32>(xz.x, xz.y - 0.35));let around = vec2<f32>(-gz, gx);rockDeflect = around * smoothstep(3.5, -0.2, dR) * 1.15;' +
    '}let flowCoord = (xz.y * 1.38 + latOffset * dCxDz * 0.42 + vConverge) * coreVel + rockDeflect.y;let crossCoord = latOffset + rockDeflect.x;return vec2<f32>(crossCoord, flowCoord);' +
    '}fn getAbyssWaveHeight(xz: vec2<f32>, time: f32, flowSpd: f32, roughMult: f32) -> f32 {let t = time * flowSpd;let sUv = getAbyssStreamUV(xz);let coreW = smoothstep(9.5, 1.0, abs(sUv.x));' +
    'let w1 = (fbm(vec2<f32>(sUv.x * 0.55 + sUv.y * 0.18, sUv.y * 0.45 - t * 1.35)) - 0.5) * 0.18;let w2 = (ridgedFbm(vec2<f32>(sUv.x * 1.15 - sUv.y * 0.25, sUv.y * 0.85 - t * 1.95)) - 0.42) * 0.11;' +
    'let w3 = (fbm(OCT_ROT * vec2<f32>(sUv.x * 2.1, sUv.y * 1.7 - t * 2.5)) - 0.5) * 0.05;let dR = rockFlat(vec2<f32>(xz.x, xz.y));let dRUp = rockFlat(vec2<f32>(xz.x, xz.y - 0.7));' +
    'let rockSurge = smoothstep(1.4, -0.1, dR) * smoothstep(0.3, -0.35, dRUp - dR) * 0.16;return ((w1 + w2) * (0.45 + 0.55 * coreW) + w3) * roughMult + rockSurge;' +
    '}fn getAbyssWaterNormal(xz: vec2<f32>, time: f32, flowSpd: f32, roughMult: f32) -> vec3<f32> {let e = 0.085;let hC = getAbyssWaveHeight(xz, time, flowSpd, roughMult);' +
    'let hX = getAbyssWaveHeight(xz + vec2<f32>(e, 0.0), time, flowSpd, roughMult);let hZ = getAbyssWaveHeight(xz + vec2<f32>(0.0, e), time, flowSpd, roughMult);' +
    'let sUv = getAbyssStreamUV(xz);let t = time * flowSpd;let micro1 = textureSampleLevel(u_noiseTex, u_noiseSamp, vec2<f32>(sUv.x * 2.8, sUv.y * 2.2 - t * 2.4) * 0.070, 0.0).rg - 0.5;' +
    'let micro2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * vec2<f32>(sUv.x * 4.5, sUv.y * 3.8 - t * 3.1)) * 0.110, 0.0).gb - 0.5;var slp = vec2<f32>((hC - hX) / e, (hC - hZ) / e) * 1.35 + (micro1 * 0.16 + micro2 * 0.11) * roughMult;' +
    'let rainRipAmtA = smoothstep(0.05, 0.90, u.u_weatherA.y) * (1.0 - smoothstep(1.22, 1.68, flowSpd));if (rainRipAmtA > 0.02) {let rpUv = xz * 4.4; let rpCell = floor(rpUv);' +
    ' let rnd = hash21(rpCell);if (rnd > mix(0.86, 0.36, rainRipAmtA)) {let age = fract(time * 1.7 + rnd * 11.0);let rpOff = (vec2<f32>(hash21(rpCell + vec2<f32>(1.3, 1.3)), hash21(rpCell + vec2<f32>(5.7, 5.7))) - vec2<f32>(0.5, 0.5)) * 0.42;' +
    'let rpDelta = fract(rpUv) - vec2<f32>(0.5, 0.5) - rpOff;let d = length(rpDelta);let ring = cos((d - age * 0.44) * 50.0) * smoothstep(0.09, 0.0, abs(d - age * 0.44)) * (1.0 - age);' +
    'slp = slp + normalize(rpDelta + vec2<f32>(1e-4, 1e-4)) * ring * 0.12 * rainRipAmtA;}}return normalize(vec3<f32>(slp.x, 1.0, slp.y));}fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32, simpleMode: bool) -> vec3<f32> {' +
    'let y = max(e.y, 0.0); let isSnowW = (u.u_weatherB.x > 0.5);var zenith = vec3<f32>(0.032, 0.155, 0.485); var horizon = vec3<f32>(0.46, 0.72, 0.92); var sunCol = vec3<f32>(1.08, 0.96, 0.80);' +
    'let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonNightLum = select(0.0, pow(max(0.0, moonNightIllum), 2.1), moonNightIllum > 1e-4);' +
    'if (timeMode > 2.5) {let skyMoonK = mix(0.12, 0.72, moonNightLum);zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);' +
    'horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);' +
    '} else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32); horizon = vec3<f32>(1.12, 0.44, 0.12); sunCol = vec3<f32>(1.15, 0.54, 0.18);} else if (timeMode > 0.5) {' +
    'zenith = vec3<f32>(0.075, 0.245, 0.62); horizon = vec3<f32>(1.08, 0.66, 0.36); sunCol = vec3<f32>(1.10, 0.80, 0.52);}if (isSnowW && timeMode < 2.5) { zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75);' +
    ' horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80); }let optRay = 1.0 - exp(-y * 4.8); var midSky = mix(horizon, zenith, 0.46);if (timeMode > 0.5 && timeMode <= 2.5) {' +
    'let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));' +
    '}var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0); let mieForward = pow(max(0.0, sDot), 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;' +
    'sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), exp(-y * 22.0) * (1.0 - badSky * 0.55) * 0.18);if (timeMode <= 2.5) {let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
    'let sunCorona = (pow(max(0.0, sDot), 16.0) * 0.14 + pow(max(0.0, sDot), 140.0) * 0.55 + pow(max(0.0, sDot), 900.0) * 2.2) * (1.0 - badSky * 0.92);sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);' +
    '} else {let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));' +
    'let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);' +
    'let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);' +
    'let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0; let cell1 = floor(starGrid1); let rnd1 = hash21(cell1);let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;' +
    'let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7; let cell2 = floor(starGrid2); let rnd2 = hash21(cell2);' +
    'let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, fract(rnd1 * 37.3 + rnd2 * 19.1)));' +
    'let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * (0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2)) * starElev;' +
    '}if (e.y > 0.012) {let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);if (!simpleMode) {let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'sky = mix(sky, select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5), cirrusWisp * 0.26);' +
    '}let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;let clBase = fbm(cUv * 2.2);var clDensity = clBase;' +
    'var clTrans = 0.72;if (!simpleMode) {clDensity = clBase * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;let sunStepUv = cUv + sunDir.xz * 0.045;' +
    'clTrans = exp(-max(0.0, (fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32) - clDensity + 0.18) * 4.2);}let silverLining = (pow(max(0.0, sDot), 5.0) * 0.42 + pow(max(0.0, sDot), 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);' +
    'let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
    'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));if (timeMode > 2.5) { clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum;' +
    ' clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum; }var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.14, 0.0, 1.0));if (badSky > 0.1) {' +
    ' clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92); }sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));' +
    'if (!simpleMode && timeMode <= 2.5 && sDot > 0.35 && badSky < 0.82) {var shaftAcc = 0.0;for (var gi: i32 = 1; gi <= 5; gi = gi + 1) {let gt = f32(gi) / 5.0;' +
    'let gUv = mix(cUv, cUv + sunDir.xz * 0.14, gt);let gDen = fbm(gUv * 2.2) * 0.68 + ridgedFbm(gUv * 3.9) * 0.32;shaftAcc = shaftAcc + (1.0 - smoothstep(0.42, 0.72, gDen)) * (1.0 - gt * 0.5);' +
    '}let shaftBeam = (shaftAcc / 5.0) * pow(max(0.0, sDot), 4.5) * smoothstep(0.36, 0.02, e.y) * (1.0 - clMask * 0.65) * (1.0 - badSky);sky = sky + sunCol * shaftBeam * select(0.18, 0.32, timeMode > 0.5);' +
    '}}var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) { overcastBase = vec3<f32>(0.025, 0.04, 0.07);' +
    ' }sky = mix(sky, overcastBase, badSky * 0.78);if (u.u_weatherA.z > 0.05) {let fogAmt = clamp(u.u_weatherA.z, 0.0, 1.0);let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));' +
    'let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));let sunGlowFog = (pow(max(0.0, sDot), 4.0) * 0.18 + pow(max(0.0, sDot), 16.0) * 0.14) * (1.0 - fogAmt * 0.45);' +
    'var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;if (timeMode > 1.5 && timeMode <= 2.5) { fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;' +
    ' }else if (timeMode > 2.5) { fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4; }sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));' +
    '}return sky;}' +
    'struct StaticG { a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, k: f32 };' +
    // 動かない計算をまとめた関数。結果は 空の色×a + 雲影×b + c で合成する (kは遠い山のかすみ)
    'fn shadeAbyssMountain(dir: vec3<f32>, wSpX: f32, sunDir: vec3<f32>, sunCol: vec3<f32>, badSky: f32, nightMoonMul: f32, isSpringS: bool, isAutumnS: bool, isWinterS: bool) -> StaticG {var g: StaticG;if (dir.y >= -0.25 && dir.y < 0.48) {let himaMassif = ridgedFbm(vec2<f32>(wSpX * 0.72 + 1.35, 1.2));let himaHorn = ridgedFbm(vec2<f32>(wSpX * 1.65 - 1.85, 2.7));' +
    'let himaArete = ridgedFbm(vec2<f32>(wSpX * 3.80 + 0.65, 4.9));let rangeMod = 0.78 + 0.28 * sin(wSpX * 0.85 + 0.5);let himaSpire = (pow(max(0.0, himaMassif), 1.55) * 0.24 + pow(max(0.0, himaHorn), 1.50) * 0.10 + himaArete * 0.028) * rangeMod;' +
    'let abMtnH = 0.075 + himaSpire + fbm(vec2<f32>(wSpX * 7.5, 1.4)) * 0.012;if (dir.y < abMtnH) {let abElev = clamp((dir.y + 0.08) / max(0.05, abMtnH + 0.08), 0.0, 1.0);' +
    'let slopeTilt = (abMtnH - dir.y) * 1.15;let abGullyL = ridgedFbm(vec2<f32>((wSpX - 0.014) * 8.5 + slopeTilt * 2.0, dir.y * 26.0));let abGullyR = ridgedFbm(vec2<f32>((wSpX + 0.014) * 8.5 + slopeTilt * 2.0, dir.y * 26.0));' +
    'let abMtnN = normalize(vec3<f32>((abGullyL - abGullyR) * 2.6, 0.52, -0.82));let abPat = fbm(vec2<f32>(wSpX * 18.0, dir.y * 28.0));let himaGranite = mix(vec3<f32>(0.12, 0.15, 0.19), vec3<f32>(0.28, 0.31, 0.36), abGullyL * 0.65 + abPat * 0.35);' +
    'var abMtnAlb = mix(mix(vec3<f32>(0.032, 0.115, 0.048), vec3<f32>(0.10, 0.22, 0.075), abPat), himaGranite, smoothstep(0.28, 0.64, abElev));if (isSpringS) {' +
    ' abMtnAlb = mix(abMtnAlb, vec3<f32>(0.86, 0.62, 0.72), smoothstep(0.58, 0.86, fbm(vec2<f32>(wSpX * 4.6, dir.y * 16.0))) * smoothstep(0.36, 0.08, abElev) * 0.58);' +
    ' }else if (isAutumnS) { abMtnAlb = mix(abMtnAlb, mix(vec3<f32>(0.68, 0.22, 0.04), vec3<f32>(0.84, 0.52, 0.08), abPat), smoothstep(0.45, 0.12, abElev) * 0.82);' +
    ' }var alpSnowMask = 0.0;if (isWinterS) {alpSnowMask = smoothstep(0.18, 0.46, abElev + (abGullyL - 0.48) * 0.26);} else if (abs(u.u_season - 1.0) >= 0.2) {' +
    'alpSnowMask = smoothstep(0.68, 0.92, abElev + (abGullyL - 0.50) * 0.20) * 0.75;}let glacierSnow = mix(vec3<f32>(0.56, 0.66, 0.80), vec3<f32>(0.82, 0.86, 0.92), clamp(0.35 + max(abMtnN.x, 0.0) * 0.65, 0.0, 1.0));' +
    'abMtnAlb = mix(abMtnAlb, glacierSnow, alpSnowMask * 0.90);let abLSc = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);g.a = abMtnAlb * (0.42 + 0.24 * max(abMtnN.y, 0.0)) * abLSc;g.b = abMtnAlb * sunCol * max(dot(abMtnN, sunDir), 0.0) * 0.68 * abLSc;' +
    'let baseHazeMtn = smoothstep(0.0, 0.22, abElev);g.k = (0.55 + 0.35 * baseHazeMtn) * (1.0 - u.u_weatherA.z * 0.65);}}return g;}' +
    'fn shadeAbyssGround(ori: vec3<f32>, dir: vec3<f32>, tHitA: f32, matIdA: f32, sunDir: vec3<f32>, sunCol: vec3<f32>, badSky: f32, abyssWaterLevel: f32, stormSurgeAb: f32, lScaleA: f32, isSpringS: bool, isAutumnS: bool, isWinterS: bool) -> StaticG {var g: StaticG;let hp = ori + dir * tHitA;var n = calcAbyssNormal(hp);let gLow = fbm(hp.xz * 0.4 + hp.y * 0.3);' +
    'let gMed = ridgedFbm(hp.xz * 1.5 - hp.y * 0.9);let gFine = noise(hp.xz * 26.0 + hp.y * 22.0);var alb = mix(vec3<f32>(0.38, 0.37, 0.36), vec3<f32>(0.76, 0.75, 0.71), gMed * 0.65 + gFine * 0.35);' +
    'if (matIdA > 5.5) {alb = mix(vec3<f32>(0.06, 0.24, 0.05), vec3<f32>(0.24, 0.44, 0.11), gLow);if (isAutumnS || isWinterS) { alb = mix(vec3<f32>(0.34, 0.25, 0.09), vec3<f32>(0.56, 0.44, 0.18), gLow);' +
    ' }} else {let cxSoil = abyssCenterX(hp.z) - smoothstep(22.0, 56.0, hp.z) * 4.2;let forestSoilMask = smoothstep(0.14, 0.36, hp.y) * smoothstep(9.5, 6.0, hp.y) * smoothstep(0.38, 0.68, n.y) * smoothstep(11.5, 15.5, hp.z) * smoothstep(92.0, 76.0, hp.z) * smoothstep(cxSoil - 3.2, cxSoil - 6.4, hp.x);' +
    'let soilCol = mix(vec3<f32>(0.045, 0.018, 0.007), vec3<f32>(0.105, 0.048, 0.016), gLow * 0.65 + gFine * 0.35);let bankMoss = smoothstep(0.05, 0.24, hp.y - abyssWaterLevel) * smoothstep(0.95, 0.38, hp.y - abyssWaterLevel) * smoothstep(0.42, 0.78, n.y) * smoothstep(0.32, 0.74, gLow * 0.6 + gMed * 0.4);' +
    'let moss = smoothstep(0.38, 1.25, hp.y) * smoothstep(0.45, 0.82, n.y) * smoothstep(0.42, 0.76, gLow);let mossCol = select(vec3<f32>(0.045, 0.19, 0.055), vec3<f32>(0.14, 0.22, 0.10), isWinterS);' +
    'alb = mix(alb, mossCol, clamp(moss * 0.74 + bankMoss * 0.82, 0.0, 0.92) * (1.0 - forestSoilMask * 0.85));alb = mix(alb, soilCol, forestSoilMask * 0.96);' +
    'let farValleyMask = smoothstep(30.0, 62.0, hp.z) * smoothstep(0.05, 0.85, hp.y - abyssWaterLevel);var farValleyForest = mix(vec3<f32>(0.035, 0.125, 0.055), vec3<f32>(0.13, 0.27, 0.10), gMed);' +
    'if (isSpringS) { farValleyForest = mix(farValleyForest, vec3<f32>(0.90, 0.62, 0.74), smoothstep(0.55, 0.85, gLow) * 0.55); }else if (isAutumnS) { farValleyForest = mix(farValleyForest, mix(vec3<f32>(0.74, 0.23, 0.04), vec3<f32>(0.90, 0.56, 0.08), gMed), 0.85);' +
    ' }let farValleyRock = mix(vec3<f32>(0.16, 0.18, 0.22), vec3<f32>(0.36, 0.39, 0.43), gMed);alb = mix(alb, mix(farValleyForest, farValleyRock, smoothstep(4.2, 11.0, hp.y)), farValleyMask * 0.88);' +
    'if (isWinterS && hp.y > 0.22) {let groundSnow = smoothstep(0.32, 0.76, n.y + (gLow - 0.45) * 0.35) * smoothstep(0.18, 0.58, hp.y);alb = mix(alb, vec3<f32>(0.93, 0.96, 1.0), groundSnow * 0.94);' +
    '}}if (matIdA > 2.5 && matIdA < 3.5) {let rockStrataA = smoothstep(0.28, 0.82, ridgedFbm(vec2<f32>(hp.x * 1.8 - hp.y * 2.6, hp.z * 1.4)));let graniteGritA = noise(hp.xz * 64.0 + hp.y * 58.0) * 0.55 + noise(OCT_ROT * hp.xz * 140.0 + hp.y * 120.0) * 0.45;' +
    'let boulderMoss = smoothstep(0.35, 1.15, hp.y - abyssWaterLevel) * smoothstep(0.58, 0.88, n.y) * smoothstep(0.46, 0.82, gLow);var rockBaseA = mix(mix(vec3<f32>(0.22, 0.22, 0.22), vec3<f32>(0.42, 0.41, 0.40), rockStrataA), mix(vec3<f32>(0.48, 0.47, 0.44), vec3<f32>(0.62, 0.60, 0.56), gFine * 0.55 + graniteGritA * 0.45), smoothstep(0.25, 0.85, n.y * 0.65 + rockStrataA * 0.35));' +
    'rockBaseA = rockBaseA * (0.84 + 0.26 * graniteGritA) * (0.88 + 0.12 * rockStrataA);alb = mix(rockBaseA, select(vec3<f32>(0.04, 0.17, 0.05), vec3<f32>(0.15, 0.22, 0.11), isWinterS), boulderMoss * 0.68);' +
    'n = normalize(n + vec3<f32>((gMed - 0.5) * 0.42 + (graniteGritA - 0.5) * 0.28, 0.0, (gFine - 0.5) * 0.34 + (graniteGritA - 0.5) * 0.24));}var stoneBump = vec3<f32>(0.0);' +
    'let wetRim = smoothstep(0.28, -0.02, hp.y - abyssWaterLevel);if (matIdA < 2.5 && hp.y < 1.35) {let nearShelfW = smoothstep(18.0, 13.0, hp.z) * smoothstep(1.35, 0.72, hp.y) * (1.0 - smoothstep(11.5, 15.0, hp.z) * smoothstep(2.5, -1.0, hp.x));' +
    'let shoreGravelW = smoothstep(0.55, -0.15, hp.y - abyssWaterLevel) * smoothstep(0.35, 0.75, n.y) * 0.88;let bankWeight = max(nearShelfW, shoreGravelW);' +
    'let wWarpK = hp.xz + vec2<f32>((gLow - 0.5) * 0.65 + (gMed - 0.5) * 0.28, (gMed - 0.5) * 0.65 - (gLow - 0.5) * 0.28);let gritC = noise(hp.xz * 54.0) * 0.62 + gFine * 0.38;' +
    'let gritF = noise(OCT_ROT * hp.xz * 116.0 + vec2<f32>(2.4, 6.1));var cobShd = 1.0;let cobUv = vec2<f32>(-wWarpK.x * 0.52 + wWarpK.y * 0.85, -wWarpK.x * 0.85 - wWarpK.y * 0.52) * 3.8 + vec2<f32>(13.4, 7.9);' +
    'let vCob = riverStoneLayer(cobUv, 0.05, 0.16, 0.48, 2.3, &cobShd);let cobId = fract(vCob.y); let cobDome = floor(vCob.y) * 0.0625;let cobPal = fract(cobId * 23.1);' +
    'let rockDarkBase = mix(vec3<f32>(0.32, 0.32, 0.33), vec3<f32>(0.62, 0.61, 0.58), cobPal);let rockPaleTop = mix(vec3<f32>(0.68, 0.67, 0.63), vec3<f32>(0.88, 0.86, 0.81), fract(cobId * 31.3));' +
    'let cobCol = mix(rockDarkBase, rockPaleTop, smoothstep(0.28, 0.84, cobDome * 0.65 + gMed * 0.35)) * (0.84 + 0.24 * gritC) * (0.90 + 0.16 * gritF);var bankRock = cobCol * mix(0.28, 1.0, cobShd);' +
    'var medShd = 1.0;let medUv = vec2<f32>(wWarpK.x * 0.80 + wWarpK.y * 0.60, -wWarpK.x * 0.60 + wWarpK.y * 0.80) * 8.6 + vec2<f32>(7.3, 4.1);let vMed = riverStoneLayer(medUv, 0.10, 0.16, 0.44, 0.8, &medShd);let medDome = floor(vMed.y) * 0.0625;' +
    'let medCol = mix(vec3<f32>(0.42, 0.41, 0.39), vec3<f32>(0.82, 0.80, 0.75), smoothstep(0.22, 0.82, medDome * 0.7 + fract(vMed.y) * 0.3)) * (0.86 + 0.24 * gritC);bankRock = mix(bankRock, medCol * mix(0.32, 1.0, medShd), 0.36 * (1.0 - smoothstep(0.45, 0.90, cobDome)));' +
    'let rockSlp = mix(vCob.zw * 1.6, vMed.zw * 1.3, 0.30) + vec2<f32>((gritC - 0.5) * 0.42, (gritF - 0.5) * 0.36);alb = mix(alb, bankRock, bankWeight);stoneBump = vec3<f32>(-rockSlp.x * bankWeight, 0.0, -rockSlp.y * bankWeight);' +
    '}n = normalize(n + stoneBump + vec3<f32>((gFine - 0.5) * 0.24, 0.0, (gMed - 0.5) * 0.22));let fastTerA = (tHitA > 52.0);let terAo = select(calcAbyssAO(hp, n), clamp(0.68 + 0.32 * n.y, 0.35, 1.0), fastTerA);' +
    'let terShd = select(calcAbyssShadow(hp + n * 0.06, sunDir), 1.0, fastTerA);' +
    'let rockSplashBoost = smoothstep(2.2, 0.0, rockFlat(vec2<f32>(hp.x, hp.z))) * (0.24 + stormSurgeAb * 0.45);let permWetBand = smoothstep(0.14, -0.02, hp.y - abyssWaterLevel);' +
    'let splashReach = 0.28 + rockSplashBoost + (gLow - 0.5) * 0.12;let splashWetBand = max(smoothstep(splashReach + 0.08, splashReach - 0.04, hp.y - abyssWaterLevel), smoothstep(0.12, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * 0.78);' +
    'let wetFilm = clamp(permWetBand * 0.96 + splashWetBand * 0.74, 0.0, 1.0);let capillaryRim = smoothstep(0.055, 0.0, abs((hp.y - abyssWaterLevel) - (splashReach + 0.02))) * (1.0 - permWetBand);' +
    'let waterContactAo = 1.0 - smoothstep(0.18, -0.04, hp.y - abyssWaterLevel) * 0.26;alb = mix(alb + vec3<f32>(0.04, 0.038, 0.032) * (1.0 - wetFilm), alb * 0.30, wetFilm * 0.88) * (1.0 - capillaryRim * 0.14);' +
    'let nDotS = max(dot(n, sunDir), 0.0);let spec = pow(max(dot(n, normalize(sunDir - dir)), 0.0), mix(36.0, 88.0, permWetBand)) * wetFilm * 0.78 * terShd;' +
    'let coatFresnel = (0.02 + 0.98 * pow(clamp(1.0 - max(dot(n, -dir), 0.0), 0.0, 1.0), 5.0)) * wetFilm * 0.42 * lScaleA;let envReflTer = mix(u.u_skyHorizon.rgb, u.u_skyZenith.rgb, clamp(reflect(dir, n).y * 0.85, 0.0, 1.0));' +
    'g.a = alb * (0.20 + 0.20 * max(n.y, 0.0)) * terAo * waterContactAo * lScaleA;' +
    'g.b = (alb * sunCol * nDotS * 0.82 * terShd * waterContactAo + sunCol * spec) * lScaleA;g.c = envReflTer * coatFresnel;return g;}' +
    'struct StOut { @location(0) a: vec4<f32>, @location(1) b: vec4<f32>, @location(2) c: vec4<f32> };' +
    // 視点・季節・天候が変わった時だけ実行し、3枚の画像へ保存する
    '@fragment fn fs_static(in: VsOut) -> StOut {var o: StOut;let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;' +
    ' sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + u.u_weatherA.z * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);' +
    'let isSpringS = (abs(u.u_season - 0.0) < 0.2); let isAutumnS = (abs(u.u_season - 2.0) < 0.2); let isWinterS = (abs(u.u_season - 3.0) < 0.2);var sunDir = normalize(vec3<f32>(0.24, 0.58, 0.78));' +
    ' var sunCol = vec3<f32>(1.0, 0.96, 0.90);let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);' +
    'let nightMoonMul = select(1.0, 0.14 + 0.65 * moonBrightNight, u.u_timeMode > 2.5);let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;' +
    'let fovScale = u.u_camPosFov.w; let spEye = sp;let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);' +
    ' let syPan = sin(camPanYaw);let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));' +
    'let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);' +
    'let wSpX = (dir.x / max(0.28, dir.z)) * (aspWorld / fovScale);let fwWaterLevel = 0.0;' +
    'let isLakeAbyss = true;if (isLakeAbyss) {let stormSurgeAb = clamp(u.u_weatherA.y * 0.42 + u.u_weatherA.w * 0.52 + max(0.0, (u.u_waveAmp - 0.65) * 0.28) + max(0.0, (u.u_weatherB.x - 0.7) * 0.24), 0.0, 0.78);' +
    'let abyssWaterLevel = clamp(fwWaterLevel + stormSurgeAb * 0.68, -0.04, 0.62);' +
    'sunDir = normalize(vec3<f32>(0.38, 0.58, -0.36));sunCol = vec3<f32>(2.15, 2.02, 1.82);if (u.u_timeMode > 2.5) { sunDir = normalize(vec3<f32>(-0.22, 0.45, 0.86));' +
    ' sunCol = vec3<f32>(0.56, 0.66, 0.88) * (0.12 + 0.78 * moonBrightNight); }else if (u.u_timeMode > 1.5) { sunDir = normalize(vec3<f32>(-0.56, 0.20, -0.36));' +
    ' sunCol = vec3<f32>(2.35, 1.08, 0.38); }else if (u.u_timeMode > 0.5) { sunDir = normalize(vec3<f32>(0.56, 0.24, -0.38)); sunCol = vec3<f32>(2.10, 1.56, 1.02);' +
    ' }var tWaterA = 999.0;' +
    ' var hitWaterA = false;if (dir.y < -0.0005) {tWaterA = clamp((ori.y - abyssWaterLevel) / max(0.0005, -dir.y), 1.0, 92.0);let wCand = ori + dir * tWaterA;' +
    'let splineCx = abyssCenterX(wCand.z);let maxRiverHalfW = 13.5 + smoothstep(18.0, 4.0, wCand.z) * 8.5;if (tWaterA < 90.0 && wCand.z > -18.0 && wCand.z < 82.0 && abs(wCand.x - splineCx) < maxRiverHalfW) {' +
    ' hitWaterA = true; }}let maxMarchTA = select(175.0, min(175.0, tWaterA + 1.25), hitWaterA);var tHitA = select(2.2, 7.2, dir.y > -0.05); var prevTA = tHitA;' +
    ' var matIdA = 1.0; var hitTerrainA = false;if (textureDimensions(u_geoTex).x > 1u) {let geoT = textureLoad(u_geoTex, vec2<i32>(in.pos.xy), 0).r;' +
    'if (geoT > 0.0) { hitTerrainA = true; tHitA = refineAbyssGround(ori, dir, geoT); matIdA = select(1.0, 2.0, ori.y + dir.y * tHitA > 0.35); }' +
    'else if (geoT < 0.0) { hitTerrainA = true; tHitA = refineAbyssRock(ori, dir, -geoT); matIdA = 3.0; }' +
    '} else if (dir.y < 0.56) {for (var i: i32 = 0; i < 76; i = i + 1) {let p = ori + dir * tHitA;if (p.z > 170.0 || tHitA > 175.0 || p.y < -0.05 || p.y > 48.0) {' +
    ' break; }let d = mapAbyssScene(p, &matIdA);if (d < 0.028) {hitTerrainA = true;let tMid = (prevTA + tHitA) * 0.5;if (mapAbyssScene(ori + dir * tMid, &matIdA) < 0.0) {' +
    ' tHitA = tMid; }break;}prevTA = tHitA;let inBank = (d < 2.2 && p.z < 92.0 && p.y < 6.0);let inCanopy = (d < 1.8 && p.y > 0.4 && p.z > 13.0);let fineF = inBank || inCanopy;' +
    'let stepD = d * select(0.85, 0.55, fineF);let minStep = select(0.18 + max(0.0, tHitA - 36.0) * 0.012, 0.065, fineF);let maxStep = select(1.8, 0.34 + max(0.0, tHitA - 24.0) * 0.025, fineF);' +
    'tHitA = tHitA + clamp(stepD, minStep, maxStep);}}if (!hitTerrainA && !hitWaterA && dir.y < 0.015) {hitTerrainA = true; tHitA = 148.0; matIdA = 2.0;}let lScaleA = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
    'let ground = hitTerrainA && (!hitWaterA || tHitA <= tWaterA);var g: StaticG;if (ground) { g = shadeAbyssGround(ori, dir, tHitA, matIdA, sunDir, sunCol, badSky, abyssWaterLevel, stormSurgeAb, lScaleA, isSpringS, isAutumnS, isWinterS); } else if (!hitWaterA) { g = shadeAbyssMountain(dir, wSpX, sunDir, sunCol, badSky, nightMoonMul, isSpringS, isAutumnS, isWinterS); }' +
    'o.a = vec4<f32>(g.a, select(0.0, tHitA, hitTerrainA));o.b = vec4<f32>(g.b, g.k);o.c = vec4<f32>(g.c, select(0.0, 1.0, ground));}return o;}' +
    '@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0;' +
    ' sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + u.u_weatherA.z * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);' +
    'let isSpringS = (abs(u.u_season - 0.0) < 0.2); let isAutumnS = (abs(u.u_season - 2.0) < 0.2); let isWinterS = (abs(u.u_season - 3.0) < 0.2);var sunDir = normalize(vec3<f32>(0.24, 0.58, 0.78));' +
    ' var sunCol = vec3<f32>(1.0, 0.96, 0.90);let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);' +
    'let nightMoonMul = select(1.0, 0.14 + 0.65 * moonBrightNight, u.u_timeMode > 2.5);let camPanYaw = u.u_camAim.x;let ori = u.u_camPosFov.xyz;let basePitch = u.u_camAim.y;' +
    'let fovScale = u.u_camPosFov.w; let spEye = sp;let rawDir = normalize(vec3<f32>(spEye.x * fovScale, spEye.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw);' +
    ' let syPan = sin(camPanYaw);let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let hlPower = max(0.0, u.u_hlWorld.w);' +
    'let hlAim = normalize(vec3<f32>(syPan, basePitch - 0.03, cyPan));let hlCol = vec3<f32>(1.02, 0.96, 0.90) * hlPower;let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);' +
    'let wSpX = (dir.x / max(0.28, dir.z)) * (aspWorld / fovScale);let fwWaterLevel = 0.0;var horSky = mix(u.u_skyHorizon.rgb, u.u_skyZenith.rgb, 0.10);var col = horSky;' +
    'let isLakeAbyss = true;var maxSolidT = 92.0; var solidHitDist = 1550.0;if (isLakeAbyss) {let stormSurgeAb = clamp(u.u_weatherA.y * 0.42 + u.u_weatherA.w * 0.52 + max(0.0, (u.u_waveAmp - 0.65) * 0.28) + max(0.0, (u.u_weatherB.x - 0.7) * 0.24), 0.0, 0.78);' +
    'let flowAb = 2.25 + stormSurgeAb * 0.95;let roughAb = 1.75 + stormSurgeAb * 1.25;let abyssWaterLevel = clamp(fwWaterLevel + stormSurgeAb * 0.68, -0.04, 0.62);' +
    'sunDir = normalize(vec3<f32>(0.38, 0.58, -0.36));sunCol = vec3<f32>(2.15, 2.02, 1.82);if (u.u_timeMode > 2.5) { sunDir = normalize(vec3<f32>(-0.22, 0.45, 0.86));' +
    ' sunCol = vec3<f32>(0.56, 0.66, 0.88) * (0.12 + 0.78 * moonBrightNight); }else if (u.u_timeMode > 1.5) { sunDir = normalize(vec3<f32>(-0.56, 0.20, -0.36));' +
    ' sunCol = vec3<f32>(2.35, 1.08, 0.38); }else if (u.u_timeMode > 0.5) { sunDir = normalize(vec3<f32>(0.56, 0.24, -0.38)); sunCol = vec3<f32>(2.10, 1.56, 1.02);' +
    ' }horSky = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, false);col = horSky;if (u.u_weatherA.w > 0.15) { col = mix(col, applySkyLightning(col, dir, wSpX, u.u_time, false), smoothstep(0.15, 0.85, u.u_weatherA.w));' +
    ' }var tWaterA = 999.0;' +
    ' var hitWaterA = false;if (dir.y < -0.0005) {tWaterA = clamp((ori.y - abyssWaterLevel) / max(0.0005, -dir.y), 1.0, 92.0);let wCand = ori + dir * tWaterA;' +
    'let splineCx = abyssCenterX(wCand.z);let maxRiverHalfW = 13.5 + smoothstep(18.0, 4.0, wCand.z) * 8.5;if (tWaterA < 90.0 && wCand.z > -18.0 && wCand.z < 82.0 && abs(wCand.x - splineCx) < maxRiverHalfW) {' +
    ' hitWaterA = true; }}let maxMarchTA = select(175.0, min(175.0, tWaterA + 1.25), hitWaterA);var tHitA = select(2.2, 7.2, dir.y > -0.05); var prevTA = tHitA;' +
    ' var matIdA = 1.0; var hitTerrainA = false;let stOn = textureDimensions(u_stA).x > 1u;let stPx = vec2<i32>(in.pos.xy);let stA = textureLoad(u_stA, stPx, 0); let stB = textureLoad(u_stB, stPx, 0); let stC = textureLoad(u_stC, stPx, 0);' +
    'if (stOn) { hitTerrainA = stA.a > 0.0; if (hitTerrainA) { tHitA = stA.a; } } else if (textureDimensions(u_geoTex).x > 1u) {let geoT = textureLoad(u_geoTex, vec2<i32>(in.pos.xy), 0).r;' +
    'if (geoT > 0.0) { hitTerrainA = true; tHitA = refineAbyssGround(ori, dir, geoT); matIdA = select(1.0, 2.0, ori.y + dir.y * tHitA > 0.35); }' +
    'else if (geoT < 0.0) { hitTerrainA = true; tHitA = refineAbyssRock(ori, dir, -geoT); matIdA = 3.0; }' +
    '} else if (dir.y < 0.56) {for (var i: i32 = 0; i < 76; i = i + 1) {let p = ori + dir * tHitA;if (p.z > 170.0 || tHitA > 175.0 || p.y < -0.05 || p.y > 48.0) {' +
    ' break; }let d = mapAbyssScene(p, &matIdA);if (d < 0.028) {hitTerrainA = true;let tMid = (prevTA + tHitA) * 0.5;if (mapAbyssScene(ori + dir * tMid, &matIdA) < 0.0) {' +
    ' tHitA = tMid; }break;}prevTA = tHitA;let inBank = (d < 2.2 && p.z < 92.0 && p.y < 6.0);let inCanopy = (d < 1.8 && p.y > 0.4 && p.z > 13.0);let fineF = inBank || inCanopy;' +
    'let stepD = d * select(0.85, 0.55, fineF);let minStep = select(0.18 + max(0.0, tHitA - 36.0) * 0.012, 0.065, fineF);let maxStep = select(1.8, 0.34 + max(0.0, tHitA - 24.0) * 0.025, fineF);' +
    'tHitA = tHitA + clamp(stepD, minStep, maxStep);}}if (!stOn && !hitTerrainA && !hitWaterA && dir.y < 0.015) {hitTerrainA = true; tHitA = 148.0; matIdA = 2.0;}let lScaleA = select(1.0, 0.26 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.36);' +
    'let groundVis = select(hitTerrainA && (!hitWaterA || tHitA <= tWaterA), stC.a > 0.5, stOn);var g = StaticG(stA.rgb, stB.rgb, stC.rgb, stB.a);' +
    'if (!stOn) { if (groundVis) { g = shadeAbyssGround(ori, dir, tHitA, matIdA, sunDir, sunCol, badSky, abyssWaterLevel, stormSurgeAb, lScaleA, isSpringS, isAutumnS, isWinterS); } else if (!hitWaterA) { g = shadeAbyssMountain(dir, wSpX, sunDir, sunCol, badSky, nightMoonMul, isSpringS, isAutumnS, isWinterS); } }' +
    'if (!groundVis && !hitWaterA && g.k > 0.0) { col = mix(horSky * 0.96, horSky * g.a + g.b, g.k); }' +
    'if (groundVis) {let hp = ori + dir * tHitA; solidHitDist = tHitA;let cloudShdT = calcStreamCloudShadow(hp, sunDir, u.u_time, u.u_weatherB.y, badSky);let lit = horSky * g.a + g.b * cloudShdT + g.c;' +
    'let morningMist = select(0.0, exp(-max(0.0, hp.y) * 0.55) * smoothstep(14.0, 50.0, tHitA) * 0.48, u.u_timeMode > 0.5 && u.u_timeMode < 1.5);col = mix(lit, horSky * 0.95, clamp(smoothstep(75.0, 165.0, tHitA) * 0.18 + morningMist + u.u_weatherA.z * 0.65, 0.0, 0.90));' +
    '}if (hitWaterA && !groundVis) {var pw = ori + dir * tWaterA;let wH3d = getAbyssWaveHeight(pw.xz, u.u_time, flowAb, roughAb);pw = pw + dir * (-wH3d / min(-0.04, dir.y));' +
    'pw.y = abyssWaterLevel + wH3d;let wDepth = max(0.02, pw.y - getAbyssBedY(pw.xz));let pxZ = tWaterA * fovScale * 2.0 / max(f32(textureDimensions(u_geoTex).y), 220.0) / max(0.05, -dir.y);let aaFine = 1.0 - smoothstep(0.03, 0.11, pxZ); let aaMid = 1.0 - smoothstep(0.08, 0.34, pxZ);' +
    'let wnRaw = getAbyssWaterNormal(pw.xz, u.u_time, flowAb, roughAb);let wn = normalize(mix(vec3<f32>(wnRaw.x * 0.35, wnRaw.y, wnRaw.z * 0.35), wnRaw, aaMid));let refrRay = refract(dir, wn, 0.75);' +
    'var bedAlb = vec3<f32>(0.22, 0.24, 0.20) * lScaleA;if (tWaterA < 52.0) {let bedP = pw.xz + refrRay.xz * (wDepth / max(0.25, -refrRay.y));let bUv = bedP * 4.2;' +
    'let bCell = floor(bUv);let bRnd = hash21(bCell);let bOff = (vec2<f32>(hash21(bCell + vec2<f32>(1.7, 3.1)), hash21(bCell + vec2<f32>(5.3, 8.2))) - vec2<f32>(0.5, 0.5)) * 0.42;' +
    'let stoneDisc = smoothstep(0.46, 0.14, length(fract(bUv) - vec2<f32>(0.5, 0.5) - bOff)) * step(0.18, bRnd);let sandBase = mix(vec3<f32>(0.24, 0.23, 0.20), vec3<f32>(0.42, 0.40, 0.35), fbm(bedP * 2.8));' +
    'let riverStone = mix(vec3<f32>(0.16, 0.18, 0.17), vec3<f32>(0.54, 0.52, 0.47), fract(bRnd * 19.0));let cFlowUv = bedP * 3.4 + wn.xz * 4.2 + vec2<f32>(0.0, -u.u_time * flowAb * 0.85);' +
    'let cFlowUv2 = OCT_ROT * bedP * 4.1 - wn.xz * 3.6 + vec2<f32>(u.u_time * flowAb * 0.30, 0.0);let cR = pow(clamp((1.0 - abs(noise(cFlowUv + vec2<f32>(0.07, 0.02)) * 2.0 - 1.0)) * (1.0 - abs(noise(cFlowUv2 + vec2<f32>(0.05, -0.02)) * 2.0 - 1.0)), 0.0, 1.0), 3.1);' +
    'let cG = pow(clamp((1.0 - abs(noise(cFlowUv + vec2<f32>(0.04, 0.02)) * 2.0 - 1.0)) * (1.0 - abs(noise(cFlowUv2 + vec2<f32>(0.03, -0.02)) * 2.0 - 1.0)), 0.0, 1.0), 3.1);' +
    'let cB = pow(clamp((1.0 - abs(noise(cFlowUv + vec2<f32>(0.01, 0.02)) * 2.0 - 1.0)) * (1.0 - abs(noise(cFlowUv2 + vec2<f32>(0.01, -0.02)) * 2.0 - 1.0)), 0.0, 1.0), 3.1);' +
    'let caustCol = sunCol * vec3<f32>(cR * 0.82, cG * 0.98, cB * 1.02) * exp(-wDepth * 0.52) * (1.0 - badSky * 0.85) * 1.05;bedAlb = (mix(sandBase, riverStone, stoneDisc * 0.88) + caustCol) * lScaleA;' +
    '}let muddyA = clamp(u.u_weatherA.y * 0.72 + u.u_weatherA.w * 0.56, 0.0, 1.0);let shallowTint = mix(vec3<f32>(0.14, 0.32, 0.30), vec3<f32>(0.28, 0.23, 0.16), muddyA * 0.88) * lScaleA;' +
    'let deepCol = mix(select(vec3<f32>(0.028, 0.125, 0.148), vec3<f32>(0.008, 0.028, 0.038), u.u_timeMode > 2.5), select(vec3<f32>(0.22, 0.17, 0.11), vec3<f32>(0.06, 0.05, 0.03), u.u_timeMode > 2.5), muddyA * 0.90) * lScaleA;' +
    'let waterTint = mix(shallowTint, deepCol, smoothstep(0.18, 2.2, wDepth));let polCut = clamp(u.u_polarized, 0.0, 1.0);let absorb = exp(-vec3<f32>(0.68, 0.34, 0.30) * wDepth * mix(0.85, 0.36, polCut));' +
    'let shallowClear = smoothstep(0.55, 0.02, wDepth) * 0.34;let trans = clamp(exp(-wDepth * mix(0.48, 0.18, polCut)) + shallowClear, 0.0, 0.98) * (1.0 - muddyA * 0.84);' +
    'let bodyWater = mix(waterTint, bedAlb * absorb, clamp(trans, 0.0, 0.96));let reflDir = reflect(dir, wn);var reflCol = getUnifiedSky(reflDir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, true);' +
    'let dxWall = abs(pw.x - abyssCenterX(pw.z));let treeSpire = ridgedFbm(vec2<f32>((pw.x + wn.x * 5.5) * 0.42, (pw.z + wn.z * 5.5) * 0.28));let wallTopAng = (0.28 + treeSpire * 0.24) * smoothstep(2.0, 11.0, dxWall);' +
    'let wallRefl = smoothstep(wallTopAng + 0.08, max(0.01, wallTopAng - 0.06), reflDir.y) * smoothstep(2.0, 9.0, dxWall);let wallShade = 0.55 + 0.45 * fbm(vec2<f32>((pw.x + wn.x * 4.0) * 0.8, reflDir.y * 18.0));' +
    'let wallReflCol = select(select(vec3<f32>(0.032, 0.105, 0.048), vec3<f32>(0.36, 0.15, 0.05), isAutumnS), vec3<f32>(0.28, 0.27, 0.26), isWinterS) * wallShade * lScaleA;' +
    'reflCol = mix(reflCol, wallReflCol, clamp(wallRefl * 0.94, 0.0, 0.95));var rockReflHit = 0.0;for (var ri: i32 = 1; ri <= 6; ri = ri + 1) {let rp = pw + reflDir * (f32(ri) * 0.85);' +
    'if (rp.y < getAbyssBedY(rp.xz) || mapRocksOnly(rp) < 0.15) { rockReflHit = 1.0 - f32(ri) * 0.13; break; }}' +
    'if (rockReflHit > 0.01) {let rockShadowCol = vec3<f32>(0.11, 0.13, 0.14) * lScaleA;reflCol = mix(reflCol, rockShadowCol, clamp(rockReflHit * 0.92, 0.0, 0.92));' +
    '}let cosV = max(dot(wn, -dir), 0.0);let fres = (0.04 + 0.96 * pow(max(0.0, 1.0 - cosV), 3.8)) * mix(0.88, 0.22, polCut);var waterCol = mix(bodyWater, reflCol, clamp(fres, 0.0, 0.95));' +
    'let dRock = rockFlat(vec2<f32>(pw.x, pw.z));var isUpStreamHit = 0.0;var isDownStreamWake = 0.0;var isSideShear = 0.0;if (dRock < 5.5) {let dRockUp = rockFlat(vec2<f32>(pw.x, pw.z - 0.85));' +
    'let dRockDown = rockFlat(vec2<f32>(pw.x, pw.z + 1.25));let dRockL = rockFlat(vec2<f32>(pw.x - 0.75, pw.z));let dRockR = rockFlat(vec2<f32>(pw.x + 0.75, pw.z));' +
    'isUpStreamHit = smoothstep(0.30, -0.35, dRockUp - dRock);isDownStreamWake = smoothstep(0.40, -0.30, dRockDown - dRock);isSideShear = smoothstep(0.15, 0.65, abs(dRockR - dRockL));' +
    '}let sUvW = getAbyssStreamUV(pw.xz);let phW0 = fract(u.u_time * flowAb * 0.34);let phW1 = fract(phW0 + 0.5);let blW = abs(phW0 * 2.0 - 1.0);let eddyWarp = (fbm(vec2<f32>(sUvW.x * 0.68, sUvW.y * 0.52 - u.u_time * flowAb * 0.95)) - 0.5) * 2.4;' +
    'let eddyWarp2 = (fbm(vec2<f32>(sUvW.x * 1.35 + eddyWarp, sUvW.y * 1.05 - u.u_time * flowAb * 1.35)) - 0.5) * 1.4;let turbA = fbm(vec2<f32>((sUvW.x + eddyWarp) * 1.15, (sUvW.y + eddyWarp2) * 0.95 - phW0 * 6.8));' +
    'let turbB = fbm(vec2<f32>((sUvW.x + eddyWarp) * 1.15, (sUvW.y + eddyWarp2) * 0.95 - phW1 * 6.8) + vec2<f32>(4.2, 6.8));let flowStreak = mix(turbA, turbB, blW);' +
    'let cellUv = vec2<f32>((sUvW.x - eddyWarp * 0.55) * 4.6, (sUvW.y + eddyWarp2 * 0.4) * 3.8 - u.u_time * flowAb * 2.2);var cellShd = 1.0;let vBubble = riverStoneLayer(cellUv, 0.22, 0.15, 0.45, 1.7, &cellShd);' +
    'let cellNet = mix(0.30, 1.0, aaMid) * smoothstep(0.18, 0.78, 1.0 - vBubble.x) * smoothstep(0.38, 0.82, flowStreak);let microAer = mix(0.5, noise(vec2<f32>((sUvW.x + eddyWarp2 * 0.3) * 22.0, sUvW.y * 18.0 - u.u_time * flowAb * 2.8)), aaFine);' +
    'let bubbleWeb = clamp(cellNet * 0.78 + smoothstep(0.48, 0.86, flowStreak) * (0.40 + 0.60 * microAer), 0.0, 1.0);let spGrid = vec2<f32>((sUvW.x + eddyWarp * 0.8) * 11.5, (sUvW.y + eddyWarp2 * 0.5) * 9.5 - u.u_time * flowAb * 2.2);' +
    'let spCell = floor(spGrid);let spRnd = hash21(spCell);let spOff = (vec2<f32>(hash21(spCell + vec2<f32>(1.3, 1.3)), hash21(spCell + vec2<f32>(4.7, 4.7))) - vec2<f32>(0.5, 0.5)) * 0.55;' +
    'let splashDrop = mix(0.10, smoothstep(0.34, 0.03, length(fract(spGrid) - vec2<f32>(0.5, 0.5) - spOff)) * step(0.40, spRnd), aaFine);let bowCrash = smoothstep(0.95, -0.08, dRock) * (0.35 + 0.65 * isUpStreamHit) * smoothstep(0.32, 0.74, flowStreak * 0.65 + microAer * 0.35);' +
    'let sideShearFoam = smoothstep(1.25, -0.05, dRock) * isSideShear * smoothstep(0.48, 0.84, flowStreak * 0.7 + eddyWarp2 * 0.15) * 0.82;let wakeTurb = fbm(vec2<f32>((sUvW.x + eddyWarp) * 2.4, sUvW.y * 1.8 - u.u_time * flowAb * 2.6));' +
    'let wakeTrail = smoothstep(4.2 + flowAb * 0.8, 0.0, dRock) * isDownStreamWake * smoothstep(0.48, 0.82, wakeTurb) * (0.85 + stormSurgeAb * 0.45);let rockSpray = smoothstep(0.75, -0.08, dRock) * splashDrop * (1.15 + 0.55 * isUpStreamHit + stormSurgeAb * 0.5);' +
    'let rapidBoil = smoothstep(mix(0.58, 0.42, stormSurgeAb), 0.86, flowStreak) * bubbleWeb * smoothstep(7.5, 0.5, dxWall) * (0.88 + stormSurgeAb * 0.65);' +
    'let bankLace = fbm(vec2<f32>(pw.x * 7.5 + eddyWarp * 1.8, pw.z * 7.5 - u.u_time * 1.5));let bankLap = smoothstep(0.18, 0.0, wDepth) * smoothstep(0.48, 0.84, bankLace * 0.65 + microAer * 0.35) * (0.78 + stormSurgeAb * 0.35);' +
    'var finBrkA = 0.0;if (tWaterA < 52.0 && wDepth > 0.08 && abs(sUvW.x) < 7.6) {let streamVelA = mix(0.62, 1.28, smoothstep(7.6, 1.2, abs(sUvW.x))) * flowAb;' +
    'let downTravelA = u.u_time * streamVelA * 1.15;let eddyLatA = sin(sUvW.y * 0.48 - downTravelA * 0.35 + sUvW.x * 0.6) * 0.18;let debUvA = vec2<f32>((sUvW.x + eddyLatA) * 0.82, (sUvW.y - downTravelA) * 0.78);' +
    'let debIdA = floor(debUvA); let debRndA = hash21(debIdA + vec2<f32>(9.1, 3.7));let debCutA = select(0.93, 0.85, u.u_weatherA.y > 0.35 || u.u_weatherA.w > 0.35 || u.u_waveAmp > 1.35);' +
    'if (debRndA > debCutA) {let hitWallW_A = smoothstep(2.5, 8.2, pw.x) * smoothstep(9.0, 14.5, pw.z);let farSweepW_A = smoothstep(15.5, 29.0, pw.z);let baseDebAng = mix(0.28, 2.28, max(hitWallW_A * 0.92, farSweepW_A));' +
    'let dDebA = fract(debUvA) - 0.5 - (vec2<f32>(hash21(debIdA + 2.3), hash21(debIdA + 7.9)) - 0.5) * 0.42;let debAngA = baseDebAng + (debRndA - 0.5) * 0.48 + sin(u.u_time * 2.6 + debRndA * 14.0) * 0.22;' +
    'let rDebA = vec2<f32>(dDebA.x * cos(debAngA) - dDebA.y * sin(debAngA), dDebA.x * sin(debAngA) + dDebA.y * cos(debAngA));let mainBrA = smoothstep(0.028, 0.011, abs(rDebA.y - sin(rDebA.x * 7.0) * 0.024)) * step(abs(rDebA.x), 0.30);' +
    'let twigA = smoothstep(0.016, 0.005, length(rDebA - clamp(rDebA.x, 0.02, 0.19) * vec2<f32>(1.0, 0.72) - vec2<f32>(0.02, -0.01)));let brMaskA = clamp(max(mainBrA, twigA), 0.0, 1.0);' +
    'waterCol = mix(waterCol, mix(vec3<f32>(0.14, 0.09, 0.04), vec3<f32>(0.28, 0.18, 0.09), fract(debRndA * 23.0)) * lScaleA, brMaskA * 0.95 * exp(-tWaterA * 0.022));' +
    '}let lfUvA = vec2<f32>((sUvW.x + eddyLatA * 1.35) * 1.52, (sUvW.y - downTravelA * 1.06 + sin(sUvW.x * 0.9 + u.u_time * 0.5) * 0.25) * 1.48);let lfIdA = floor(lfUvA);' +
    ' let lfFA = fract(lfUvA) - 0.5;let lfRndA = hash21(lfIdA + vec2<f32>(4.1, 8.7));if (lfRndA > select(0.82, 0.68, isAutumnS)) {let dLfA = lfFA - (vec2<f32>(hash21(lfIdA + 1.9), hash21(lfIdA + 6.3)) - 0.5) * 0.50;' +
    'let lfAngA = u.u_time * 1.35 + lfRndA * 12.0;let rLfA = vec2<f32>(dLfA.x * cos(lfAngA) - dLfA.y * sin(lfAngA), dLfA.x * sin(lfAngA) + dLfA.y * cos(lfAngA)) * vec2<f32>(1.0, 1.75);' +
    'if (length(rLfA) < 0.115) {let leafColA = select(select(select(vec3<f32>(0.16, 0.38, 0.10), vec3<f32>(0.96, 0.72, 0.82), isSpringS), mix(vec3<f32>(0.84, 0.22, 0.05), vec3<f32>(0.94, 0.64, 0.10), fract(lfRndA * 19.0)), isAutumnS), vec3<f32>(0.34, 0.24, 0.12), isWinterS);' +
    'waterCol = mix(waterCol, leafColA * lScaleA, 0.92 * exp(-tWaterA * 0.028));}}}let foamAmt = clamp(bowCrash * 1.55 + sideShearFoam + wakeTrail + rockSpray * 1.35 + rapidBoil + bankLap + finBrkA * 0.75, 0.0, 0.98);' +
    'let fUvBase = vec2<f32>(sUvW.x * 8.5 + eddyWarp * 2.2, sUvW.y * 6.0 - u.u_time * flowAb * 2.1);let fH0 = ridgedFbm(fUvBase) * 0.65 + (1.0 - vBubble.x) * 0.35;' +
    'let fHx = ridgedFbm(fUvBase + vec2<f32>(0.18, 0.0)) * 0.65 + (1.0 - vBubble.x) * 0.35;let fHz = ridgedFbm(fUvBase + vec2<f32>(0.0, 0.18)) * 0.65 + (1.0 - vBubble.x) * 0.35;' +
    'let foamBumpN = normalize(vec3<f32>((fH0 - fHx) * 3.8 * foamAmt, 1.0, (fH0 - fHz) * 3.8 * foamAmt));let foamDiff = 0.42 + 0.58 * max(dot(foamBumpN, sunDir), 0.0);' +
    'let foamSpec = pow(max(dot(foamBumpN, normalize(sunDir - dir)), 0.0), 28.0) * 0.55 * foamAmt;let foamCrest = smoothstep(0.22, 0.84, foamAmt * 0.62 + fH0 * 0.38);' +
    'let foamBaseA = select(vec3<f32>(0.96, 0.99, 1.0) * foamDiff + sunCol * foamSpec, vec3<f32>(0.24, 0.29, 0.44) * foamDiff, u.u_timeMode > 2.5);let foamSubTint = select(vec3<f32>(0.18, 0.52, 0.68) * foamDiff, vec3<f32>(0.08, 0.14, 0.26), u.u_timeMode > 2.5);' +
    'let foamColA = mix(foamSubTint, foamBaseA, foamCrest);waterCol = mix(waterCol, foamColA, smoothstep(0.06, 0.92, foamAmt));let cloudShdW = calcStreamCloudShadow(pw, sunDir, u.u_time, u.u_weatherB.y, badSky);' +
    'let gAW = noise(OCT_ROT * pw.xz * 12.0 + vec2<f32>(u.u_time * 0.95, -u.u_time * 1.45));let gBW = noise(OCT_ROT * OCT_ROT * pw.xz * 19.0 + vec2<f32>(-u.u_time * 0.85, u.u_time * 1.65));' +
    'let sparkW = aaFine * smoothstep(0.70, 0.96, gAW * gBW * 1.75) * exp(-tWaterA * 0.018) * pow(max(dot(wn, normalize(sunDir - dir)), 0.0), 42.0) * 1.85;let softGlint = (pow(max(dot(reflDir, sunDir), 0.0), 56.0) * 0.55 + sparkW) * (1.0 - badSky * 0.85) * mix(1.0, 0.12, polCut) * (1.0 - foamAmt * 0.75);' +
    'waterCol = waterCol * (0.66 + 0.34 * cloudShdW) + sunCol * cloudShdW * softGlint;let waterMist = select(0.0, smoothstep(14.0, 50.0, tWaterA) * 0.40, u.u_timeMode > 0.5 && u.u_timeMode < 1.5);' +
    'col = mix(waterCol, horSky * 0.95, clamp(smoothstep(45.0, 90.0, tWaterA) * 0.25 + waterMist + u.u_weatherA.z * 0.65, 0.0, 0.90));}let maxRayT = min(select(102.0, tHitA, hitTerrainA), select(102.0, tWaterA, hitWaterA));' +
    'if (maxRayT > 4.2 && maxRayT < 54.0 && dir.y < 0.14) {' +
    // 原本の40段の霧を、岩のまわりを通る区間だけに絞って同じ濃さで積算する
    'let tEnter = max(4.2, (2.2 - ori.y) / min(-0.001, dir.y)); let tExit = min(maxRayT, 52.0);if (tExit > tEnter) {var sprayMistAcc = 0.0; var microSparkleAcc = 0.0;let pixJitter = hash21(in.pos.xy + fract(u.u_time * 17.3) * 53.0);' +
    'let sunFwd = pow(max(0.0, dot(dir, sunDir)), 4.0);let sprayCol = mix(vec3<f32>(0.88, 0.95, 1.0), horSky * 0.52 + sunCol * (0.68 + 0.65 * sunFwd), 0.48) * lScaleA;let stepT = (tExit - tEnter) / 40.0;' +
    'var rockEl = array<vec4<f32>, 4>(vec4<f32>(-6.8, 16.2, 5.95, 4.90), vec4<f32>(10.8, 22.2, 8.05, 6.48), vec4<f32>(-31.5, 36.0, 9.80, 8.05), vec4<f32>(-8.2, 37.5, 8.58, 6.83));' +
    'for (var ri: i32 = 0; ri < 4; ri = ri + 1) {let el = rockEl[ri]; let eo = (ori.xz - el.xy) / el.zw; let ed = dir.xz / el.zw;let ea = max(dot(ed, ed), 0.000001); let eb = dot(eo, ed); let ec = eb * eb - ea * (dot(eo, eo) - 1.0);' +
    'if (ec <= 0.0) { continue; }let es = sqrt(ec); let ta = max(tEnter, (-eb - es) / ea); let tb = min(tExit, (-eb + es) / ea);if (tb <= ta) { continue; }let wS = (tb - ta) / 8.0 / max(stepT, 0.0001);' +
    'for (var si: i32 = 0; si < 8; si = si + 1) {let tS = mix(ta, tb, (f32(si) + pixJitter) / 8.0); let fracS = (tS - tEnter) / max(tExit - tEnter, 0.001);let pS = ori + dir * tS;if (pS.y > -0.06 && pS.y < 1.85) {' +
    'let dR = rockFlat(vec2<f32>(pS.x, pS.z));let contactRim = smoothstep(0.75, 0.08, dR) * smoothstep(-0.32, 0.04, dR);if (contactRim > 0.02) {let dRUp = rockFlat(vec2<f32>(pS.x, pS.z - 0.65));' +
    'let zone = contactRim * (0.28 + 0.72 * smoothstep(0.35, -0.35, dRUp - dR));let maxH = max(0.0001, (0.38 + flowAb * 0.34) * clamp(zone, 0.0, 1.25));let hEnv = smoothstep(maxH, 0.0, pS.y) * smoothstep(-0.06, 0.03, pS.y);' +
    'if (zone > 0.02 && hEnv > 0.01) {let phS0 = fract(u.u_time * flowAb * 0.85 + fracS * 0.4); let phS1 = fract(phS0 + 0.5); let blS = abs(phS0 * 2.0 - 1.0);' +
    'let uvS0 = vec2<f32>((pS.x * 2.2 + pS.z * 1.4) * 3.8, pS.y * 4.5 - phS0 * 7.5); let uvS1 = vec2<f32>((pS.x * 1.4 - pS.z * 2.2) * 4.2, pS.y * 4.8 - phS1 * 7.5) + vec2<f32>(3.1, 7.4);' +
    'let plume = mix(ridgedFbm(uvS0), fbm(uvS1), blS);let dens = clamp(smoothstep(0.38, 0.84, plume) * hEnv * zone * 0.055 * wS, 0.0, 0.9);sprayMistAcc = sprayMistAcc + (1.0 - sprayMistAcc) * dens;' +
    'let gMicro = vec3<f32>(pS.x * 26.0, pS.y * 28.0 - phS0 * 24.0, pS.z * 26.0); let cMicro = floor(gMicro);let rMicro = hash21(cMicro.xz + vec2<f32>(cMicro.y * 31.7, floor(fracS * 40.0)));' +
    'let jMicro = (vec3<f32>(fract(rMicro * 17.1), fract(rMicro * 43.3), fract(rMicro * 17.1)) - vec3<f32>(0.5)) * 0.55;let dMicro = length(fract(gMicro) - vec3<f32>(0.5) - jMicro);' +
    'microSparkleAcc = microSparkleAcc + smoothstep(0.22, 0.02, dMicro) * step(0.62, rMicro) * hEnv * zone * 0.16 * wS;}}}}}' +
    'let totalSpray = clamp(sprayMistAcc + microSparkleAcc, 0.0, 0.90);col = mix(col, sprayCol + sunCol * microSparkleAcc * 0.85 * lScaleA, totalSpray);' +
    ' }}if (hlPower > 0.01) {let spotA = smoothstep(0.88, 0.992, dot(dir, hlAim));col = col + hlCol * 0.38 * spotA * exp(-maxRayT * 0.025);}if (u.u_weatherA.z > 0.04 && u.u_weatherA.z <= 1.25) {' +
    'let mistA = smoothstep(0.45, -0.1, dir.y) * (0.35 + 0.35 * fbm(vec2<f32>(sp.x * 2.5 + u.u_time * 0.05, dir.y * 8.0))) * clamp(u.u_weatherA.z, 0.0, 1.0);' +
    'col = mix(col, horSky, clamp(mistA, 0.0, 0.78));}maxSolidT = select(92.0, tHitA, hitTerrainA);}if (u.u_timeMode > 2.5) {for (var fi: i32 = 0; fi < 6; fi = fi + 1) {' +
    'let ff = f32(fi);let fx = sin(u.u_time * (0.30 + ff * 0.07) + ff * 2.1) * 0.85;let fy = 0.14 + sin(u.u_time * (0.48 + ff * 0.09) + ff * 3.7) * 0.12;let dF = length(vec2<f32>(wSpX - fx, dir.y - fy));' +
    'col = col + vec3<f32>(0.55, 0.96, 1.0) * exp(-dF * 58.0) * (0.45 + 0.55 * sin(u.u_time * 2.4 + ff * 4.3)) * 1.35;}}if (u.u_weatherA.y > 0.05) {let rainAmtSq = clamp(u.u_weatherA.y, 0.0, 2.0);' +
    'let rColSq = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rColSq * 0.85, clamp(squallBand * rainAmtSq * 0.34, 0.0, 0.48));}return vec4<f32>(max(col, vec3<f32>(0.0)), solidHitDist);}';

  /* ==========================================================================
   * 4-E. SPOT 3（黒潮トローリング）専用 Stage ① 背景・水面・船尾デッキ (fs_main)
   *      原本 SPOT3_ocean03.txt から全13マテリアル・全装備・航行波・曳き波ルアー・
   *      3層飛沫カーテン・海鳥7羽を100%復元＆極限GPU軽量化
   *      ・horSky 事前ベイク直結 / getUnifiedSky simpleMode 反射軽量化
   *      ・voronoiRockBlock 2×2 1パス化 / 泡法線前方差分2回化
   *      ・raymarchSea 72/6 / デッキ 56/4 / AO 2 / 影 5 / 体積散乱 4 (95m)
   *      ・樽型歪み0.0（線形ピンホール投影）・u._pad0.y 完全除去
   * ========================================================================== */
  var SPOT3_MAIN_WGSL_SRC =
    'const SPOT_IDX: f32 = 3.0;' +
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var u_noiseTex: texture_2d<f32>;@group(0) @binding(2) var u_noiseSamp: sampler;' +
    '@group(0) @binding(3) var u_bakeTex: texture_2d<f32>;@group(0) @binding(4) var u_linSamp: sampler;struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };' +
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {var pts = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0' +
    '), vec2<f32>(1.0, 1.0));let p = pts[vid]; var out: VsOut; out.pos = vec4<f32>(p, 0.0, 1.0); out.v_uv = p * 0.5 + 0.5; return out;}const OCT_ROT: mat2x2<f32> = mat2x2<f32>(1.6, 1.2, -1.2, 1.6);' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);' +
    ' }fn noise(p: vec2<f32>) -> f32 { return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).r;' +
    ' }fn fbm(p: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;let p2 = OCT_ROT * p; let p3 = OCT_ROT * p2;' +
    'return 0.5 * t0.r + 0.25 * noise(p2) + 0.125 * t0.g + 0.0625 * noise(p3);}fn ridgedFbm(p_in: vec2<f32>) -> f32 {let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p_in + 0.5) * 0.00048828125, 0.0).' +
    'rg;let n0 = 1.0 - abs(t0.r * 2.0 - 1.0); let n1 = 1.0 - abs(noise(OCT_ROT * p_in * 1.1) * 2.0 - 1.0);let n2 = 1.0 - abs(t0.g * 2.0 - 1.0);' +
    ' let n3 = 1.0 - abs(noise(OCT_ROT * OCT_ROT * p_in * 1.15) * 2.0 - 1.0);return 0.48 * n0 * n0 + 0.26 * n1 * n1 + 0.16 * n2 * n2 + 0.10 * n3 * n3;}fn rotY3(a: f32) -> mat3x3<f32> { let c = cos(a);' +
    ' let s = sin(a); return mat3x3<f32>(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c); }fn rotX3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c);' +
    ' }fn rotZ3(a: f32) -> mat3x3<f32> { let c = cos(a); let s = sin(a); return mat3x3<f32>(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0); }fn sdBox3(p: vec3<f32>, b: vec3<f32>) -> f32 { let q = abs(p) - b;' +
    ' return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }fn sdRoundBox3(p: vec3<f32>, b: vec3<f32>, r: f32) -> f32 { return sdBox3(p, b) - r;' +
    ' }fn sdCylY3(p: vec3<f32>, r: f32, h: f32) -> f32 { let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h); return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));' +
    ' }fn sdTireZ3(p: vec3<f32>, R: f32, r: f32) -> f32 { return length(vec2<f32>(length(p.xy) - R, p.z)) - r;' +
    ' }fn sdCapsule3(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r1: f32, r2: f32) -> f32 {let pa = p - a; let ba = b - a;let h = clamp(dot(pa, ba) / max(1e-5, dot(ba, ba)), 0.0, 1.0);' +
    'return length(pa - ba * h) - mix(r1, r2, h);}fn mapOffshoreTrawlDeck3D(p_in: vec3<f32>, matId: ptr<function, f32>) -> f32 {*matId = 1.0;' +
    'let p = vec3<f32>((p_in.x + 0.22) / 1.34 - 0.22, (p_in.y + 0.95) / 1.18 - 0.95, (p_in.z - 3.45) / 1.24 + 3.45);let dBound = sdBox3(p - vec3<f32>(-0.15, -0.85, 2.8), vec3<f32>(4.2, 2.4, 2.9));' +
    'if (dBound > 0.25) { return dBound * 1.18; }let q = p - vec3<f32>(-0.22, 0.0, 0.0);let symQ = vec3<f32>(abs(q.x), q.y, q.z);let sternCamber = (q.x * q.x) * 0.018;' +
    'let sideFlare = clamp((q.y + 1.48) * 0.16, 0.0, 0.14);let wallInnerX = 1.86 + sideFlare;let dTeak = max(abs(q.y + 1.46) - 0.05, max(abs(q.x) - 2.02, abs(q.z - 2.35) - 1.25));' +
    'let dStern = sdRoundBox3(q - vec3<f32>(0.0, -1.66 - sternCamber, 3.45), vec3<f32>(2.04, 0.70, 0.12), 0.028);' +
    'let dSide = sdRoundBox3(vec3<f32>(symQ.x, q.y, q.z) - vec3<f32>(wallInnerX + 0.11, -1.64, 2.35), vec3<f32>(0.12, 0.72, 1.24), 0.028);' +
    'let dCoamingS = sdRoundBox3(q - vec3<f32>(0.0, -0.945 - sternCamber, 3.45), vec3<f32>(2.03, 0.028, 0.130), 0.012);' +
    'let dCoamingL = sdRoundBox3(vec3<f32>(symQ.x, q.y, q.z) - vec3<f32>(wallInnerX + 0.11, -0.905, 2.35), vec3<f32>(0.130, 0.028, 1.24), 0.012);' +
    'let dRailPipeS = sdCapsule3(q, vec3<f32>(-1.85, -0.84 - sternCamber, 3.45), vec3<f32>(1.85, -0.84 - sternCamber, 3.45), 0.012, 0.012);' +
    'let dRailPost = sdCylY3(vec3<f32>(abs(q.x) - 1.82, q.y + 0.89 + sternCamber, q.z - 3.45), 0.011, 0.055);' +
    'let dTunaDoor = sdBox3(q - vec3<f32>(-0.18, -1.19 - sternCamber, 3.40), vec3<f32>(0.36, 0.20, 0.12));var dBest = min(min(dTeak, dStern), min(dSide, min(dCoamingS, dCoamingL)));' +
    'if (dTeak <= dBest + 0.001) { *matId = 2.0; }if (abs(q.y + 1.16 + sternCamber * 0.5) < 0.028 && (dStern < 0.02 || dSide < 0.02)) { *matId = 3.0;' +
    ' }if (dTunaDoor < 0.015 && q.y < -0.97 - sternCamber) { *matId = 4.0; }if (dCoamingS < 0.008 || dCoamingL < 0.008) { *matId = 13.0; }var dMetalAll = 99.0;' +
    'if (q.x > 0.02 && q.z > 2.55) {let dRightBox = sdBox3(q - vec3<f32>(0.82, -0.88, 3.20), vec3<f32>(0.84, 0.64, 0.52));if (dRightBox > 0.14) {dBest = min(dBest, dRightBox);' +
    '} else {let dCoolerBody = sdRoundBox3(q - vec3<f32>(1.16, -1.25, 2.95), vec3<f32>(0.28, 0.14, 0.18), 0.018);' +
    'let dCoolerLid = sdRoundBox3(q - vec3<f32>(1.16, -1.09, 2.95), vec3<f32>(0.295, 0.026, 0.195), 0.012);' +
    'let dCoolerLatch = sdBox3(vec3<f32>(abs(q.x - 1.16), q.y + 1.12, q.z - 2.76) - vec3<f32>(0.14, 0.0, 0.0), vec3<f32>(0.022, 0.032, 0.012));' +
    'if (min(dCoolerBody, dCoolerLid) < dBest) {dBest = min(dCoolerBody, dCoolerLid);*matId = select(11.0, 8.0, dCoolerLid < dCoolerBody);' +
    '}let dBakkan = sdRoundBox3(q - vec3<f32>(0.72, -1.27, 2.92), vec3<f32>(0.14, 0.14, 0.13), 0.016);let dBakkanLid = sdRoundBox3(q - vec3<f32>(0.72, -1.12, 2.92), vec3<f32>(0.148, 0.018, 0.138), 0.008);' +
    'if (min(dBakkan, dBakkanLid) < dBest) {dBest = min(dBakkan, dBakkanLid);*matId = select(12.0, 8.0, dBakkanLid < dBakkan);' +
    '}let dTamoPole = sdCapsule3(q, vec3<f32>(0.92, -1.40, 2.86), vec3<f32>(1.36, -0.78, 3.04), 0.012, 0.012);let dTamoNet = sdTireZ3(vec3<f32>(q.x - 1.42, q.y + 0.68, q.z - 3.06), 0.13, 0.011);' +
    'let dRocketBar = sdBox3(q - vec3<f32>(0.46, -0.79, 3.45), vec3<f32>(0.36, 0.014, 0.016));let dRkt1 = sdCapsule3(q, vec3<f32>(0.20, -0.94, 3.45), vec3<f32>(0.16, -0.75, 3.50), 0.022, 0.022);' +
    'let dRkt2 = sdCapsule3(q, vec3<f32>(0.46, -0.94, 3.45), vec3<f32>(0.46, -0.75, 3.50), 0.022, 0.022);let dRkt3 = sdCapsule3(q, vec3<f32>(0.72, -0.94, 3.45), vec3<f32>(0.76, -0.75, 3.50), 0.022, 0.022);' +
    'let dSp1 = sdCapsule3(q, vec3<f32>(0.20, -0.92, 3.45), vec3<f32>(0.06, -0.26, 3.68), 0.018, 0.008);let dSp2 = sdCapsule3(q, vec3<f32>(0.46, -0.92, 3.45), vec3<f32>(0.46, -0.24, 3.68), 0.018, 0.008);' +
    'let dSp3 = sdCapsule3(q, vec3<f32>(0.72, -0.92, 3.45), vec3<f32>(0.86, -0.26, 3.68), 0.018, 0.008);let dReel1 = sdCylY3(vec3<f32>(q.x - 0.14, q.z - 3.52, q.y + 0.68), 0.038, 0.032);' +
    'let dReel2 = sdCylY3(vec3<f32>(q.x - 0.46, q.z - 3.52, q.y + 0.68), 0.038, 0.032);let dReel3 = sdCylY3(vec3<f32>(q.x - 0.78, q.z - 3.52, q.y + 0.68), 0.038, 0.032);' +
    'let dReels = min(dReel1, min(dReel2, dReel3));if (dReels < dBest) { dBest = dReels; *matId = 7.0;' +
    ' }dMetalAll = min(min(dCoolerLatch, min(dTamoPole, dTamoNet)), min(min(dRocketBar, min(dRkt1, min(dRkt2, dRkt3))), min(dSp1, min(dSp2, dSp3))));' +
    '}} else if (q.x < -0.45 && q.z > 2.48) {let dLeftBox = sdBox3(q - vec3<f32>(-1.24, -0.90, 3.06), vec3<f32>(0.78, 0.62, 0.52));if (dLeftBox > 0.14) {dBest = min(dBest, dLeftBox);' +
    '} else {let dLivewell = sdRoundBox3(q - vec3<f32>(-1.46, -1.21, 3.12), vec3<f32>(0.30, 0.20, 0.24), 0.022);let dLwWin = sdBox3(q - vec3<f32>(-1.46, -1.19, 2.88), vec3<f32>(0.18, 0.10, 0.016));' +
    'if (dLivewell < dBest) {dBest = dLivewell;*matId = select(1.0, 6.0, dLwWin < 0.016);}let dLifeRing = sdTireZ3(q - vec3<f32>(-1.78, -1.00, 3.36), 0.15, 0.038);' +
    'let dRopeCoil = sdTireZ3(vec3<f32>(q.x + 1.66, q.z - 3.18, q.y + 1.39), 0.13, 0.026);if (min(dLifeRing, dRopeCoil) < dBest) { dBest = min(dLifeRing, dRopeCoil); *matId = 9.0;' +
    ' }let dSternPole = sdCylY3(q - vec3<f32>(-0.78, -0.68, 3.45), 0.016, 0.28);let dSternStrut = sdCapsule3(q, vec3<f32>(-0.92, -0.94, 3.45), vec3<f32>(-0.78, -0.58, 3.45), 0.010, 0.010);' +
    'let dGpsDome = sdCylY3(q - vec3<f32>(-0.78, -0.39, 3.45), 0.052, 0.024);let dDeckLamp = sdRoundBox3(q - vec3<f32>(-0.78, -0.45, 3.39), vec3<f32>(0.042, 0.022, 0.022), 0.008);' +
    'let dBollardBase = sdBox3(q - vec3<f32>(-0.62, -0.92, 3.45), vec3<f32>(0.055, 0.012, 0.035));let dBollard1 = sdCylY3(q - vec3<f32>(-0.645, -0.87, 3.45), 0.016, 0.045);' +
    'let dBollard2 = sdCylY3(q - vec3<f32>(-0.595, -0.87, 3.45), 0.016, 0.045);let dGaff = sdCapsule3(q, vec3<f32>(-1.84, -0.92, 2.65), vec3<f32>(-1.84, -0.92, 3.32), 0.012, 0.012);' +
    'if (dGpsDome < dBest) { dBest = dGpsDome; *matId = 1.0; }if (dDeckLamp < dBest) { dBest = dDeckLamp; *matId = 10.0;' +
    ' }dMetalAll = min(min(min(dSternPole, dSternStrut), dGaff), min(dBollardBase, min(dBollard1, dBollard2)));' +
    '}}if (symQ.x > 1.00 && q.y > -1.55 && q.z > 2.95) {let dOutBox = sdBox3(symQ - vec3<f32>(1.88, -0.55, 4.05), vec3<f32>(0.88, 1.02, 1.25));if (dOutBox > 0.16) {dMetalAll = min(dMetalAll, dOutBox);' +
    '} else {let outBase = vec3<f32>(1.74, -0.90, 3.32);let outTip = vec3<f32>(2.68, 0.34, 3.74);let midPt = mix(outBase, outTip, 0.46);let dOutMain = sdCapsule3(symQ, outBase, outTip, 0.020, 0.0045);' +
    'let dSprLow = sdCapsule3(symQ, vec3<f32>(1.54, -0.90, 3.44), midPt, 0.007, 0.0045);let dSprHigh = sdCapsule3(symQ, vec3<f32>(1.84, -0.68, 3.05), midPt, 0.006, 0.004);' +
    'let dStayWire = sdCapsule3(symQ, midPt, outTip, 0.0022, 0.0022);let dGoldRing = sdCylY3(symQ - midPt, 0.024, 0.025);' +
    'let dFlag = sdBox3(symQ - (outTip - vec3<f32>(0.04, 0.09 + sin(u.u_time * 14.0 + symQ.x * 18.0) * 0.012, 0.02)), vec3<f32>(0.055, 0.032, 0.003));' +
    'let dRodHold = sdCylY3(symQ - vec3<f32>(1.74, -0.90, 3.32), 0.028, 0.085);let dCleat = sdBox3(symQ - vec3<f32>(1.12, -0.90, 3.45), vec3<f32>(0.065, 0.018, 0.022));' +
    'dMetalAll = min(dMetalAll, min(min(dSprLow, dSprHigh), min(dStayWire, min(dRodHold, dCleat))));if (dOutMain < dBest) { dBest = dOutMain; *matId = 11.8; }if (dGoldRing < dBest) { dBest = dGoldRing;' +
    ' *matId = 7.0; }if (dFlag < dBest) { dBest = dFlag; *matId = 8.5; }}}dMetalAll = min(dMetalAll, min(dRailPipeS, dRailPost));if (dMetalAll < dBest) { dBest = dMetalAll; *matId = 5.0; }return dBest;' +
    '}fn calcOffshoreDeckNormal3D(p: vec3<f32>) -> vec3<f32> {var m = 0.0;let d0 = mapOffshoreTrawlDeck3D(p, &m);let e = vec2<f32>(0.0035, 0.0);' +
    'return normalize(vec3<f32>(mapOffshoreTrawlDeck3D(p + e.xyy, &m) - d0,mapOffshoreTrawlDeck3D(p + e.yxy, &m) - d0,mapOffshoreTrawlDeck3D(p + e.yyx, &m) - d0));' +
    '}fn calcOffshoreDeckAO3D(p: vec3<f32>, n: vec3<f32>) -> f32 {var occ = 0.0; var sca = 1.0; var m = 0.0;for (var i: i32 = 1; i <= 2; i = i + 1) {let hr = select(0.10, 0.28, i == 2);' +
    'occ = occ + max(0.0, hr - mapOffshoreTrawlDeck3D(p + n * hr, &m)) * sca * 1.45;sca = sca * 0.58;}return clamp(1.0 - occ, 0.14, 1.0);' +
    '}fn calcOffshoreDeckShadow3D(ro: vec3<f32>, rd: vec3<f32>, badSky: f32) -> f32 {if (badSky > 0.70 || u.u_timeMode > 2.5) { return 1.0; }var res = 1.0; var t = 0.08; var m = 0.0;for (var i: i32 = 0;' +
    ' i < 5; i = i + 1) {let h = mapOffshoreTrawlDeck3D(ro + rd * t, &m);res = min(res, 6.0 * h / t);t = t + clamp(h, 0.08, 0.52);if (res < 0.08 || t > 3.2) { break;' +
    ' }}return clamp(0.32 + 0.68 * res, 0.32, 1.0);}fn ggxSpecDeck(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v);let nDotH = max(dot(n, h), 0.0);' +
    ' let nDotL = max(dot(n, l), 0.0);let nDotV = max(dot(n, v), 0.001); let vDotH = max(dot(v, h), 0.0);let a = rough * rough; let a2 = a * a;let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;' +
    'let dTerm = a2 / (3.14159265 * denom * denom + 1e-5);let k = (rough + 1.0) * (rough + 1.0) * 0.125;let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));' +
    'let fTerm = f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0);return (dTerm * gTerm * fTerm) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;' +
    '}fn mapSeaCore(p_in: vec3<f32>, time: f32, amp: f32, detail4: bool) -> f32 {let p = vec3<f32>(p_in.x, p_in.y, p_in.z - time * 9.5);let rawWind = abs(u.u_weatherB.y);' +
    'let windNorm = clamp(rawWind / 20.0, 0.0, 1.0);let effAmp = max(amp, pow(max(0.0, windNorm), 1.65) * 1.45);let calmDamp = smoothstep(0.08, 0.45, effAmp);' +
    'let storm = clamp((effAmp - 0.95) / 2.4, 0.0, 1.0);let gustNoise = fbm(vec2<f32>(p.x * 0.014 - time * rawWind * 0.045, p.z * 0.022 + time * 0.08));' +
    'let gustMult = 1.0 + (gustNoise - 0.45) * 0.40 * windNorm;let baseOmega = mix(0.56, 0.48, storm) * (0.86 + 0.34 * windNorm);let g1 = sin(p.z * 0.018 + time * baseOmega * 0.36 + sin(p.x * 0.012) * 0.9);' +
    'let g2 = sin(p.z * 0.010 + time * baseOmega * 0.22 + 1.7);let setCycle = clamp((g1 * 0.55 + g2 * 0.45) * 0.5 + 0.5, 0.0, 1.0);' +
    'let waveSet = mix(1.0, mix(0.84 + 0.28 * setCycle, 0.62 + 0.58 * setCycle, storm), calmDamp);let warp = (fbm(p.xz * 0.028) - 0.5) * (2.6 + windNorm * 1.2);' +
    'let ph1 = p.z * 0.092 + p.x * (0.042 + windNorm * 0.032) + warp + time * baseOmega * 1.28;let ph2 = p.z * 0.168 - p.x * (0.075 + windNorm * 0.036) - warp * 0.7 + time * baseOmega * 1.56 + 1.1;' +
    'let ph3 = p.z * 0.046 + p.x * 0.022 + time * baseOmega * 0.84 - 0.6;let steepK = 0.24 + windNorm * 0.15;let troch1 = (sin(ph1) + steepK * sin(2.0 * ph1)) * 0.52;' +
    'let troch2 = (sin(ph2) + steepK * 0.85 * sin(2.0 * ph2)) * 0.34;let troch3 = sin(ph3) * 0.36;let swellSum = (troch1 + troch2 + troch3) * 0.92;' +
    'let smoothCross = sin(p.x * 0.18 + p.z * 0.15 + time * 1.05) * cos(p.x * 0.15 - p.z * 0.20 + time * 0.88);let crossWeight = (0.05 + storm * 0.26 + windNorm * 0.24) * effAmp * calmDamp;' +
    'let stormWallScale = 0.95 + pow(max(0.0, storm), 1.25) * 1.55;var h = swellSum * (effAmp * stormWallScale) * waveSet * gustMult + smoothCross * crossWeight - 0.15;let wZ = max(0.0, p_in.z - 3.42);' +
    'let wX = abs(p_in.x + 0.22);if (wZ > 0.0 && wZ < 160.0) {let kArmX = 2.45 + wZ * 0.38;let dArm = wX - kArmX;' +
    'let kCrest = exp(-dArm * dArm * 1.35) * cos(dArm * 2.4 - time * 6.8) * 0.38 * exp(-wZ * 0.014) * smoothstep(0.0, 1.4, wZ);let propW = 1.75 + wZ * 0.14;' +
    'let transomWall = exp(-pow(abs((wZ - 1.35) / 1.45), 2.0)) * smoothstep(2.85, 0.4, wX) * (0.42 + 0.12 * sin(p_in.x * 3.2 + time * 11.0));' +
    'let propSwell = exp(-(wX * wX) / max(0.5, propW * propW)) * (0.20 * sin(wZ * 1.9 - time * 14.5) + 0.14) * exp(-wZ * 0.018) * smoothstep(0.0, 0.8, wZ);h = h + kCrest + transomWall + propSwell;' +
    '}if (detail4 && (calmDamp > 0.03 || windNorm > 0.04)) {let windAdv = vec2<f32>(-time * rawWind * 0.045, time * (0.24 + rawWind * 0.032));' +
    'let wUv = vec2<f32>(p.x * 0.42 + u.u_lightB.x * 3.5, p.z * 0.64) + windAdv;let smoothChop = fbm(wUv * 0.42) * 0.58 + fbm(OCT_ROT * wUv * 0.95 + vec2<f32>(-time * 0.20, time * 0.15)) * 0.42;' +
    'let chopEnergy = smoothstep(0.02, 0.50, windNorm) * (0.20 + windNorm * 0.65) * gustMult;h = h + (smoothChop - 0.50) * min(0.32, max(effAmp, 0.18) * 0.14) * chopEnergy;}return p_in.y - h;' +
    '}fn calcCloudShadowSea(p: vec3<f32>, sunDir: vec3<f32>, time: f32, windX: f32, badSky: f32) -> f32 {let skyProj = p.xz + sunDir.xz * (420.0 / max(0.18, sunDir.y));' +
    'let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);let cUv = skyProj * 0.00082 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
    'let clDen = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;let clCov = smoothstep(mix(0.46, 0.14, badSky), mix(0.82, 0.52, badSky), clDen);' +
    'return clamp(1.0 - clCov * 0.68, 0.28, 1.0);}fn mapLow(p: vec3<f32>, time: f32, amp: f32) -> f32 { return mapSeaCore(p, time, amp, false);' +
    ' }fn mapHigh(p: vec3<f32>, time: f32, amp: f32) -> f32 { return mapSeaCore(p, time, amp, true);' +
    ' }fn getSeaNormal(p: vec3<f32>, eps: f32, time: f32, amp: f32) -> vec3<f32> {let dx = mapHigh(vec3<f32>(p.x + eps, p.y, p.z), time, amp) - mapHigh(vec3<f32>(p.x - eps, p.y, p.z), time, amp);' +
    'let dz = mapHigh(vec3<f32>(p.x, p.y, p.z + eps), time, amp) - mapHigh(vec3<f32>(p.x, p.y, p.z - eps), time, amp);return normalize(vec3<f32>(dx, 2.0 * eps, dz));' +
    '}fn raymarchSea(ori: vec3<f32>, dir: vec3<f32>, time: f32, amp: f32, pOut: ptr<function, vec3<f32>>) -> f32 {let hOri = mapLow(ori, time, amp);' +
    'let mOri = select(ori, vec3<f32>(ori.x, ori.y + (0.65 - hOri), ori.z), hOri < 0.65);var t = 0.45; var prevT = 0.45;var hitSea = false; var tLo = 0.45; var tHi = 1550.0;for (var i: i32 = 0; i < 72;' +
    ' i = i + 1) {let stepLen = max(0.28, t * 0.048);t = t + stepLen; if (t > 1550.0) { break; }let h = mapHigh(mOri + dir * t, time, amp);if (h <= 0.0) { hitSea = true; tLo = prevT; tHi = t; break;' +
    ' }prevT = t;}if (!hitSea) { *pOut = mOri + dir * 1550.0; return 1550.0; }for (var j: i32 = 0; j < 6; j = j + 1) {let tMid = (tLo + tHi) * 0.5;' +
    'if (mapHigh(mOri + dir * tMid, time, amp) <= 0.0) { tHi = tMid; } else { tLo = tMid; }}let tBest = (tLo + tHi) * 0.5; *pOut = mOri + dir * tBest; return max(0.65, tBest);' +
    '}fn voronoiRockBlock(uv: vec2<f32>) -> vec3<f32> {let n = floor(uv); let f = fract(uv); var d1 = 8.0; var d2 = 8.0; var cellId = 0.0;for (var j: i32 = 0; j <= 1; j = j + 1) {for (var i: i32 = 0;' +
    ' i <= 1; i = i + 1) {let g = vec2<f32>(f32(i), f32(j)); let c = n + g; let rnd = hash21(c + vec2<f32>(4.1, 8.7));' +
    'let o = vec2<f32>(hash21(c + vec2<f32>(1.7, 5.3)), hash21(c + vec2<f32>(7.9, 2.1))) * 0.72 + 0.14;let r = g + o - f; let d = dot(r, r);if (d < d1) { d2 = d1; d1 = d; cellId = rnd;' +
    ' } else if (d < d2) { d2 = d; }}}return vec3<f32>(cellId, sqrt(max(0.0, d2)) - sqrt(max(0.0, d1)), sqrt(max(0.0, d1)));' +
    '}fn getUnifiedSky(e: vec3<f32>, sunDir: vec3<f32>, timeMode: f32, badSky: f32, time: f32, windX: f32, simpleMode: bool) -> vec3<f32> {let y = max(e.y, 0.0); let isSnowW = (u.u_weatherB.x > 0.5);' +
    'var zenith = vec3<f32>(0.032, 0.155, 0.485); var horizon = vec3<f32>(0.46, 0.72, 0.92); var sunCol = vec3<f32>(1.08, 0.96, 0.80);' +
    'let moonNightIllum = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);let moonNightLum = select(0.0, pow(max(0.0, moonNightIllum), 2.1), moonNightIllum > 1e-4);' +
    'if (timeMode > 2.5) {let skyMoonK = mix(0.12, 0.72, moonNightLum);zenith = vec3<f32>(0.0018, 0.0042, 0.016) * skyMoonK + vec3<f32>(0.0012, 0.0024, 0.0055);' +
    'horizon = vec3<f32>(0.012, 0.026, 0.056) * skyMoonK + vec3<f32>(0.004, 0.007, 0.014);sunCol = vec3<f32>(0.68, 0.80, 1.0) * mix(0.10, 0.85, moonNightLum);' +
    '} else if (timeMode > 1.5) {zenith = vec3<f32>(0.042, 0.088, 0.32); horizon = vec3<f32>(1.12, 0.44, 0.12); sunCol = vec3<f32>(1.15, 0.54, 0.18);' +
    '} else if (timeMode > 0.5) {zenith = vec3<f32>(0.075, 0.245, 0.62); horizon = vec3<f32>(1.08, 0.66, 0.36); sunCol = vec3<f32>(1.10, 0.80, 0.52);' +
    '}if (isSnowW && timeMode < 2.5) { zenith = mix(zenith, vec3<f32>(0.18, 0.25, 0.34), 0.75); horizon = mix(horizon, vec3<f32>(0.58, 0.66, 0.76), 0.80); }let optRay = 1.0 - exp(-y * 4.8);' +
    ' var midSky = mix(horizon, zenith, 0.46);if (timeMode > 0.5 && timeMode <= 2.5) {let twilightBand = select(vec3<f32>(0.54, 0.46, 0.68), vec3<f32>(0.58, 0.26, 0.44), timeMode > 1.5);' +
    'midSky = mix(midSky, twilightBand, 0.42 * (1.0 - badSky * 0.75));}var sky = mix(mix(horizon, midSky, smoothstep(0.0, 0.22, y)), zenith, optRay);let sDot = max(dot(e, sunDir), 0.0);' +
    ' let mieForward = pow(max(0.0, sDot), 5.0) * 0.16 + pow(max(0.0, sDot), 22.0) * 0.14;sky = mix(sky, horizon * 0.98 + sunCol * (0.06 + mieForward * 0.42), exp(-y * 22.0) * (1.0 - badSky * 0.55) * 0.18);' +
    'if (timeMode <= 2.5) {let sunDisc = smoothstep(0.99925, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
    'let sunCorona = (pow(max(0.0, sDot), 16.0) * 0.14 + pow(max(0.0, sDot), 140.0) * 0.55 + pow(max(0.0, sDot), 900.0) * 2.2) * (1.0 - badSky * 0.92);' +
    'sky = sky + sunCol * (mieForward * 0.42 + sunCorona + sunDisc * 9.5);} else {let moonDisc = smoothstep(0.99935, 0.99972, sDot) * (1.0 - badSky * 0.96);' +
    'let moonMaria = 0.82 + 0.18 * fbm(e.xy * 190.0 + vec2<f32>(4.2, 1.8));let moonHalo = (pow(max(0.0, sDot), 18.0) * 0.045 + pow(max(0.0, sDot), 220.0) * 0.26) * moonNightLum * (1.0 - badSky * 0.90);' +
    'sky = sky + sunCol * (moonHalo + moonDisc * moonMaria * 2.1 * moonNightLum);let galAxis = abs(e.x * 0.62 - e.y * 0.78 + 0.14);' +
    'let galBand = exp(-galAxis * galAxis * 18.0) * smoothstep(0.05, 0.32, e.y) * (1.0 - badSky * 0.92);let galDust = fbm(e.xz / max(0.25, e.y + 0.2) * 5.5);' +
    'let galRift = smoothstep(0.38, 0.68, fbm(e.xz / max(0.25, e.y + 0.2) * 11.0 + 3.1));' +
    'sky = sky + vec3<f32>(0.022, 0.032, 0.058) * galBand * galDust * (1.0 - galRift * 0.55) * (1.15 - moonNightLum * 0.55);let skyProj = (e.xz / max(0.18, e.y + 0.15));let starGrid1 = skyProj * 290.0;' +
    ' let cell1 = floor(starGrid1); let rnd1 = hash21(cell1);let starOff1 = fract(starGrid1) - 0.5 - (vec2<f32>(hash21(cell1 + 1.7), hash21(cell1 + 5.3)) - 0.5) * 0.65;' +
    'let starDot1 = smoothstep(0.26, 0.03, length(starOff1)) * step(0.9945, rnd1);let starGrid2 = skyProj * 540.0 + 13.7; let cell2 = floor(starGrid2); let rnd2 = hash21(cell2);' +
    'let starDot2 = smoothstep(0.28, 0.04, length(fract(starGrid2) - 0.5)) * step(0.992, rnd2) * (0.45 + 0.55 * galBand);' +
    'let starTint = mix(vec3<f32>(0.68, 0.82, 1.0), vec3<f32>(1.0, 0.84, 0.62), smoothstep(0.25, 0.85, fract(rnd1 * 37.3 + rnd2 * 19.1)));' +
    'let starElev = smoothstep(0.04, 0.28, e.y) * (1.0 - badSky * 0.96) * (1.0 - moonDisc);' +
    'sky = sky + starTint * (starDot1 * 1.45 + starDot2 * 0.55) * (0.68 + 0.32 * sin(time * 2.8 + rnd1 * 94.2)) * starElev;' +
    '}if (e.y > 0.012) {let windDrift = vec2<f32>(time * windX * 0.0028, time * abs(windX) * 0.0009);' +
    'if (!simpleMode) {let cirrusUv = vec2<f32>(e.x * 1.4 + e.z * 0.4, e.z * 0.35) / (e.y + 0.35) * 0.55 + vec2<f32>(u.u_lightB.x * 0.6, 0.0) + windDrift * 0.45;' +
    'let cirrusWisp = smoothstep(0.46, 0.86, fbm(cirrusUv * 3.2) * 0.6 + ridgedFbm(cirrusUv * 5.8) * 0.4) * smoothstep(0.04, 0.25, e.y) * (1.0 - badSky * 0.85);' +
    'sky = mix(sky, select(mix(vec3<f32>(0.96, 0.98, 1.0), sunCol * 1.15, 0.35), vec3<f32>(0.09, 0.13, 0.22) * moonNightLum, timeMode > 2.5), cirrusWisp * 0.26);' +
    '}let cUv = vec2<f32>(e.x, e.z) / (e.y + 0.24) * 0.40 + vec2<f32>(u.u_lightB.x, u.u_lightB.y) + windDrift;' +
    'let clDensity = fbm(cUv * 2.2) * 0.64 + ridgedFbm(cUv * 3.9) * 0.26 + fbm(OCT_ROT * cUv * 7.5) * 0.10;let sunStepUv = cUv + sunDir.xz * 0.045;' +
    'let clTrans = exp(-max(0.0, (fbm(sunStepUv * 2.2) * 0.68 + ridgedFbm(sunStepUv * 3.9) * 0.32) - clDensity + 0.18) * 4.2);' +
    'let silverLining = (pow(max(0.0, sDot), 5.0) * 0.42 + pow(max(0.0, sDot), 24.0) * 0.85) * smoothstep(0.78, 0.42, clDensity);' +
    'let clMask = smoothstep(mix(0.48, 0.12, badSky), mix(0.83, 0.54, badSky), clDensity) * smoothstep(0.012, 0.11, e.y);' +
    'var clLit = mix(vec3<f32>(0.99, 0.99, 1.0), sunCol * 1.28, select(0.16, 0.82, timeMode > 0.5)) * (0.66 + 0.52 * clTrans + silverLining);' +
    'var clShade = mix(vec3<f32>(0.54, 0.63, 0.76), vec3<f32>(0.18, 0.14, 0.30), select(0.0, 0.72, timeMode > 0.5));if (timeMode > 2.5) { clLit = vec3<f32>(0.12, 0.17, 0.28) * moonNightLum;' +
    ' clShade = vec3<f32>(0.028, 0.045, 0.090) * moonNightLum; }var clCol = mix(clShade, clLit, clamp(clTrans * 0.82 + 0.14, 0.0, 1.0));' +
    'if (badSky > 0.1) { clCol = mix(clCol, vec3<f32>(0.21, 0.25, 0.31), badSky * 0.92); }sky = mix(sky, mix(horizon, clCol, smoothstep(0.012, 0.088, e.y)), clMask * mix(0.80, 0.98, badSky));' +
    'if (!simpleMode && timeMode <= 2.5 && sDot > 0.35 && badSky < 0.82) {var shaftAcc = 0.0;for (var gi: i32 = 1; gi <= 6; gi = gi + 1) {let gt = f32(gi) / 6.0;' +
    'let gUv = mix(cUv, cUv + sunDir.xz * 0.14, gt);let gDen = fbm(gUv * 2.2) * 0.68 + ridgedFbm(gUv * 3.9) * 0.32;shaftAcc = shaftAcc + (1.0 - smoothstep(0.42, 0.72, gDen)) * (1.0 - gt * 0.5);' +
    '}let shaftBeam = (shaftAcc / 6.0) * pow(max(0.0, sDot), 4.5) * smoothstep(0.32, 0.02, e.y) * (1.0 - clMask * 0.65) * (1.0 - badSky);sky = sky + sunCol * shaftBeam * select(0.14, 0.28, timeMode > 0.5);' +
    '}}var overcastBase = select(vec3<f32>(0.24, 0.28, 0.34), vec3<f32>(0.36, 0.42, 0.50), isSnowW);if (timeMode > 2.5) { overcastBase = vec3<f32>(0.025, 0.04, 0.07);' +
    ' }sky = mix(sky, overcastBase, badSky * 0.78);if (u.u_weatherA.z > 0.05) {let fogAmt = clamp(u.u_weatherA.z, 0.0, 1.0);' +
    'let fogDrift = fbm(vec2<f32>(e.x * 2.6 - time * windX * 0.008, e.y * 8.5 + e.z * 1.8));let fogWall = mix(0.68, 1.0, exp(-y * 3.4) * (0.82 + 0.18 * fogDrift));' +
    'let sunGlowFog = (pow(max(0.0, sDot), 4.0) * 0.18 + pow(max(0.0, sDot), 16.0) * 0.14) * (1.0 - fogAmt * 0.45);var fogSkyCol = vec3<f32>(0.68, 0.73, 0.78) + sunCol * sunGlowFog;' +
    'if (timeMode > 1.5 && timeMode <= 2.5) { fogSkyCol = vec3<f32>(0.54, 0.46, 0.48) + sunCol * sunGlowFog;' +
    ' }else if (timeMode > 2.5) { fogSkyCol = vec3<f32>(0.032, 0.044, 0.064) + sunCol * sunGlowFog * 0.4; }sky = mix(sky, fogSkyCol, clamp(fogWall * fogAmt * 0.96, 0.0, 0.98));}return sky;' +
    '}fn ggxSeaSpec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {let h = normalize(l + v); let nDotH = max(dot(n, h), 0.0); let nDotL = max(dot(n, l), 0.0);' +
    'let nDotV = max(dot(n, v), 0.001); let vDotH = max(dot(v, h), 0.0);let a = rough * rough; let a2 = a * a; let denom = nDotH * nDotH * (a2 - 1.0) + 1.0;' +
    'let dTerm = a2 / (3.14159265 * denom * denom + 1e-6); let k = (rough + 1.0) * (rough + 1.0) * 0.125;let gTerm = (nDotV / (nDotV * (1.0 - k) + k)) * (nDotL / (nDotL * (1.0 - k) + k));' +
    'return (dTerm * gTerm * (f0 + (1.0 - f0) * pow(max(0.0, 1.0 - vDotH), 5.0))) / (4.0 * nDotV * nDotL + 1e-4) * nDotL;' +
    '}@fragment fn fs_main(in: VsOut) -> @location(0) vec4<f32> {let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));var sp = uv * 2.0 - 1.0; sp.x = sp.x * (u.u_res.x / max(u.u_res.y, 1.0));' +
    'let badSky = clamp(u.u_weatherA.x * 0.55 + u.u_weatherA.y * 0.78 + u.u_weatherA.z * 0.72 + u.u_weatherA.w * 0.88 + u.u_weatherB.x * 0.76, 0.0, 1.0);let isSummerS = (abs(u.u_season - 1.0) < 0.2);' +
    ' let isAutumnS = (abs(u.u_season - 2.0) < 0.2); let isWinterS = (abs(u.u_season - 3.0) < 0.2);let seasonSunY = select(select(select(0.30, 0.25, isAutumnS), 0.21, isWinterS), 0.36, isSummerS);' +
    'let seasonSunX = select(select(0.32, 0.28, isSummerS), 0.36, isWinterS);var sunDir = normalize(vec3<f32>(seasonSunX, seasonSunY, 0.90));' +
    'var sunCol = select(vec3<f32>(4.60, 4.30, 3.80), vec3<f32>(4.20, 4.05, 3.85), isWinterS) * select(1.14, 1.48, isSummerS);let moonIllumNight = clamp(0.5 - 0.5 * cos(u.u_moonPhase * 6.28318), 0.0, 1.0);' +
    'let moonBrightNight = select(0.0, pow(max(0.0, moonIllumNight), 2.1), moonIllumNight > 1e-4);let nightMoonMul = select(1.0, 0.09 + 0.58 * moonBrightNight, u.u_timeMode > 2.5);' +
    'if (u.u_timeMode > 2.5) {sunDir = normalize(vec3<f32>(-0.22, 0.26, 0.94)); sunCol = vec3<f32>(0.62, 0.72, 0.92) * (0.06 + 0.68 * moonBrightNight);' +
    '} else if (u.u_timeMode > 1.5) {sunDir = normalize(vec3<f32>(-0.30, 0.13, 0.94)); sunCol = vec3<f32>(3.45, 1.52, 0.48);} else if (u.u_timeMode > 0.5) {sunDir = normalize(vec3<f32>(0.28, 0.15, 0.95));' +
    ' sunCol = vec3<f32>(3.05, 2.18, 1.38);}let offStorm = clamp((u.u_waveAmp - 0.28) / 1.55, 0.0, 1.0);let offAmp = 0.35 + pow(max(0.0, offStorm), 1.15) * 2.15;let offSpd = mix(0.82, 1.32, offStorm);' +
    'let seaEncPh = u.u_time * (0.72 + offStorm * 0.52);let swellRaw = sin(seaEncPh * 0.44) * 0.68 + sin(u.u_time * 0.88 * offSpd + 0.7) * 0.32;' +
    'let gravSwell = select(swellRaw * 0.90, swellRaw * 1.42, swellRaw < 0.0);let slamSlot = floor(u.u_time * 0.115);let slamPh = fract(u.u_time * 0.115);let slamRnd = hash21(vec2<f32>(slamSlot, 13.7));' +
    'let slamActive = step(0.20, slamRnd) * smoothstep(0.06, 0.46, offStorm);let crestLift = sin(clamp(slamPh / 0.26, 0.0, 1.0) * 3.14159) * step(slamPh, 0.26) * slamActive * (0.85 + offStorm * 1.45);' +
    'let slamHit = exp(-pow(abs((slamPh - 0.28) * 16.0), 2.0)) * slamActive * (0.95 + offStorm * 1.55);' +
    'let slamBounce = exp(-max(0.0, slamPh - 0.28) * 7.5) * cos((slamPh - 0.28) * 38.0) * step(0.28, slamPh) * slamActive * (0.50 + offStorm * 0.80);' +
    'let staggerRec = smoothstep(0.26, 0.36, slamPh) * pow(max(0.0, 1.0 - smoothstep(0.36, 0.78, slamPh)), 1.45) * slamActive * (0.55 + offStorm * 0.95);' +
    'let stagSign = select(-1.0, 1.0, fract(slamRnd * 19.3) > 0.5);let staggerRoll = (sin((slamPh - 0.28) * 22.0) * 0.60 + stagSign * 0.50) * staggerRec * 0.10;' +
    'let staggerDipY = -sin(clamp((slamPh - 0.27) / 0.34, 0.0, 1.0) * 3.14159) * staggerRec * 0.52;let staggerShiftX = stagSign * sin(clamp((slamPh - 0.27) / 0.44, 0.0, 1.0) * 3.14159) * staggerRec * 0.40;' +
    'let boatRoll = u.u_boatMotion.z;let boatPitch = u.u_boatMotion.y;let boatHeave = u.u_boatMotion.x;' +
    'let lagRoll = (sin(u.u_time * 0.68 * offSpd - 0.28) * 0.026 + sin(seaEncPh * 0.33 - 0.35) * 0.012) * offAmp + staggerRoll * 0.55;' +
    'let lagPitch = (cos(seaEncPh * 0.44 - 0.52) * 0.095 + cos(u.u_time * 0.96 * offSpd - 0.25) * 0.038) * offAmp + staggerDipY * 0.18;let camPanYaw = clamp(u.u_lightA.x, -1.0, 1.0) * 0.45;' +
    'let stanceCamX = clamp(u.u_weatherB.w, -1.0, 1.0) * 0.85;let userPitchOffset = clamp(u._pad0.x, -0.35, 0.25);let headTiltY = lagRoll;let hookZoom = 0.0;let breathBobY = sin(u.u_time * 1.35) * 0.0014;' +
    'let shakeAmp = (offStorm * 0.0022 + slamHit * 0.011);let camShake = vec2<f32>(sin(u.u_time * 34.0) * 0.65 + cos(u.u_time * 53.0) * 0.35, cos(u.u_time * 41.0) * 0.65 + sin(u.u_time * 61.0) * 0.35) * sh' +
    'akeAmp;let ori = u.u_camPosFov.xyz;let basePitch = -0.22 + userPitchOffset + boatPitch * 0.82 + camShake.y;let effFov = 0.68;let fovScale = effFov; let spEye = sp;let cRollCam = cos(boatRoll * 0.65);' +
    ' let sRollCam = sin(boatRoll * 0.65);let spRolled = vec2<f32>(spEye.x * cRollCam - spEye.y * sRollCam, spEye.x * sRollCam + spEye.y * cRollCam);' +
    'let rawDir = normalize(vec3<f32>(spRolled.x * fovScale + camShake.x, spRolled.y * fovScale + basePitch, 1.0));let cyPan = cos(camPanYaw); let syPan = sin(camPanYaw);' +
    'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));let hlPower = max(0.0, u.u_hlWorld.w);let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);' +
    'let hlAim = u.u_hlWorld.xyz;let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;let aspWorld = u.u_res.x / max(u.u_res.y, 1.0);let wSpX = (dir.x / max(0.28, dir.z)) * (aspWorld / fovScale);' +
    'var col = getUnifiedSky(dir, sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, false);let horSky = u.u_skyHorizon.rgb;let farFogVisW = clamp(1.0 - u.u_weatherA.z * 0.92, 0.0, 1.0);' +
    'var preHitD = false; var preTD = 0.0; var preDMat = 1.0;var preDOri = vec3<f32>(0.0); var preDDir = vec3<f32>(0.0);' +
    'var preRotDeck = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));var preRDirL = vec3<f32>(0.0);' +
    'if (uv.y < 0.96 && abs(sp.x) < 2.8) {let relRoll = (boatRoll - lagRoll) * 0.55;let relPitch = (boatPitch - lagPitch) * 0.65;' +
    'preDOri = vec3<f32>(stanceCamX * 0.72 + staggerShiftX * 0.55, 0.28 + clamp(u.u_lightA.y, -1.0, 1.0) * 0.18 + staggerDipY * 0.35, 1.68);let dFovP = effFov * 1.0285;' +
    'let dDirRawP = normalize(vec3<f32>(spEye.x * dFovP + camShake.x, spEye.y * dFovP - 0.22 + userPitchOffset + relPitch + camShake.y + breathBobY, 1.0));' +
    'preDDir = normalize(vec3<f32>(dDirRawP.x * cyPan + dDirRawP.z * syPan, dDirRawP.y, -dDirRawP.x * syPan + dDirRawP.z * cyPan));preRotDeck = rotZ3(relRoll) * rotX3(relPitch);' +
    'let rOriLP = preRotDeck * preDOri;preRDirL = preRotDeck * preDDir;let invDdP = 1.0 / select(preRDirL, vec3<f32>(1e-5), abs(preRDirL) < vec3<f32>(1e-5));' +
    'let dt1P = (vec3<f32>(-4.50, -2.85, 0.85) - rOriLP) * invDdP;let dt2P = (vec3<f32>(4.50, 0.95, 6.45) - rOriLP) * invDdP;' +
    'let dtNearP = max(max(min(dt1P.x, dt2P.x), min(dt1P.y, dt2P.y)), min(dt1P.z, dt2P.z));let dtFarP = min(min(max(dt1P.x, dt2P.x), max(dt1P.y, dt2P.y)), max(dt1P.z, dt2P.z));preTD = max(0.35, dtNearP);' +
    ' var prevTD = preTD;if (dtFarP >= preTD && dtNearP < 6.2) {for (var di: i32 = 0; di < 56; di = di + 1) {if (preTD > dtFarP) { break;' +
    ' }let ddP = mapOffshoreTrawlDeck3D(rOriLP + preRDirL * preTD, &preDMat);if (ddP < 0.0022) {preHitD = true; var tLoD = prevTD; var tHiD = preTD;for (var bi: i32 = 0; bi < 4;' +
    ' bi = bi + 1) {let tMidD = (tLoD + tHiD) * 0.5;if (mapOffshoreTrawlDeck3D(rOriLP + preRDirL * tMidD, &preDMat) < 0.0) { tHiD = tMidD; } else { tLoD = tMidD; }}preTD = (tLoD + tHiD) * 0.5; break;' +
    '}prevTD = preTD;preTD = preTD + max(0.018, ddP * 0.85);}}}var waterHitDist = 999.0;' +
    ' let baseDeepWater = select(vec3<f32>(0.0005, 0.015, 0.092), vec3<f32>(0.0001, 0.003, 0.024) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let baseSssCol = select(vec3<f32>(0.006, 0.098, 0.295), vec3<f32>(0.002, 0.025, 0.085) * nightMoonMul, u.u_timeMode > 2.5);if (!preHitD && dir.y < 0.045) {var p = vec3<f32>(0.0);' +
    'let dist = raymarchSea(ori, dir, u.u_time, u.u_waveAmp, &p);waterHitDist = dist; let waveH = p.y;let pScroll = vec2<f32>(p.x, p.z - u.u_time * 9.5);let relP = p - ori;' +
    ' let stormN = clamp((u.u_waveAmp - 1.6) / 2.4, 0.0, 1.0);let eps = max(mix(0.014, 0.036, stormN), dot(relP, relP) * mix(0.00007, 0.00016, stormN));var n = getSeaNormal(p, eps, u.u_time, u.u_waveAmp);' +
    'let rawWindSea = abs(u.u_weatherB.y); let windNormSea = clamp(rawWindSea / 20.0, 0.0, 1.0);let effAmpSea = max(u.u_waveAmp, pow(max(0.0, windNormSea), 1.65) * 1.45);' +
    'let wDrift1 = vec2<f32>(-u.u_time * rawWindSea * 0.038, u.u_time * (0.11 + rawWindSea * 0.015));' +
    'let texN1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (pScroll * vec2<f32>(1.35, 1.85) + wDrift1) * 0.012, 0.0).rgb - 0.5;' +
    'let texN2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * pScroll * vec2<f32>(2.9, 3.8) - wDrift1 * 0.85) * 0.018, 0.0).rgb - 0.5;var nearRipSlope = vec2<f32>(0.0);' +
    'if (dist < 72.0) {let texN3 = textureSampleLevel(u_noiseTex, u_noiseSamp, (pScroll * 8.2 + vec2<f32>(u.u_time * 0.52, -u.u_time * 0.38)) * 0.024, 0.0).rgb - 0.5;' +
    'let texN4 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * pScroll * 16.5 - vec2<f32>(u.u_time * 0.42, u.u_time * 0.32)) * 0.028, 0.0).rgb - 0.5;' +
    'nearRipSlope = (texN3.rb * 0.056 + texN4.rg * 0.036) * exp(-dist * 0.034);}var rainRipSlope = vec2<f32>(0.0);if (u.u_weatherA.y > 0.05 && dist < 44.0) {let rDropUv = pScroll * 6.5;' +
    ' let rCell = floor(rDropUv); let rF = fract(rDropUv) - 0.5; let rSeed = hash21(rCell);let rPhase = fract(u.u_time * 2.4 + rSeed * 19.7);' +
    'let rDist = length(rF - (vec2<f32>(hash21(rCell + 3.1), hash21(rCell + 7.4)) - 0.5) * 0.45);' +
    'let ring = sin((rDist - rPhase * 0.44) * 58.0) * exp(-abs(rDist - rPhase * 0.44) * 26.0) * (1.0 - rPhase) * step(0.45, rSeed);' +
    'rainRipSlope = normalize(rF + vec2<f32>(1e-4)) * ring * clamp(u.u_weatherA.y, 0.0, 1.8) * 0.14 * exp(-dist * 0.055);' +
    '}let seaGust = fbm(vec2<f32>(pScroll.x * 0.016 - u.u_time * rawWindSea * 0.055, pScroll.y * 0.026 + u.u_time * 0.09));let gustPatch = smoothstep(0.32, 0.78, seaGust) * windNormSea;' +
    'let texNFar = textureSampleLevel(u_noiseTex, u_noiseSamp, (pScroll * vec2<f32>(0.45, 1.15) + vec2<f32>(u.u_time * 0.11, -u.u_time * 0.09)) * 0.010, 0.0).rgb - 0.5;' +
    'let farSlope = texNFar.rg * 0.085 * exp(-dist * 0.0020);var wakeRipSlope = vec2<f32>(0.0);' +
    'if (p.z > 3.2 && p.z < 55.0 && abs(p.x + 0.22) < 9.5) {let wTex1 = textureSampleLevel(u_noiseTex, u_noiseSamp, (vec2<f32>(p.x * 9.5, p.z * 4.2 - u.u_time * 14.0) + texN1.rg * 2.4) * 0.028, 0.0).rgb - ' +
    '0.5;let wTex2 = textureSampleLevel(u_noiseTex, u_noiseSamp, (OCT_ROT * vec2<f32>(p.x * 18.0, p.z * 8.5 - u.u_time * 18.0)) * 0.034, 0.0).rgb - 0.5;' +
    'wakeRipSlope = (wTex1.rg * 0.12 + wTex2.rb * 0.08) * exp(-max(0.0, p.z - 3.4) * 0.045) * smoothstep(9.5, 1.5, abs(p.x + 0.22));' +
    '}let slickField = fbm(vec2<f32>(pScroll.x * 0.012 + fbm(pScroll * 0.025) * 1.8, pScroll.y * 0.032 - u.u_time * 0.015));' +
    'let currentSlick = 1.0 - smoothstep(0.46, 0.54, abs(slickField - 0.50)) * 0.45 * (1.0 - smoothstep(0.5, 1.6, u.u_waveAmp));let waveRipBoost = clamp(u.u_waveAmp * 0.55, 0.0, 0.90);' +
    'let ripGain = (0.48 + pow(max(0.0, windNormSea), 0.85) * 1.18 + waveRipBoost * 0.65) * (0.78 + gustPatch * 0.55) * currentSlick;' +
    'let fineSlope = ((texN1.rg * 0.185 + texN2.gb * 0.135) * exp(-dist * 0.0062) + farSlope + nearRipSlope * 1.35) * ripGain + wakeRipSlope + rainRipSlope;' +
    'n = normalize(n + vec3<f32>(fineSlope.x, 0.0, fineSlope.y));let cosTheta = clamp(max(dot(n, -dir), 0.0), 0.0, 1.0);let fresnel = clamp((0.02 + 0.98 * pow(max(0.0, 1.0 - cosTheta), 4.6)), 0.0, 0.96);' +
    'let refl = getUnifiedSky(reflect(dir, n), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, true);let polCut = clamp(u.u_polarized, 0.0, 1.0);' +
    'let crestHeight = clamp((waveH + 0.15) / max(0.15, u.u_waveAmp), -1.0, 1.2);let selfShadow = clamp(0.14 + 0.86 * smoothstep(-0.88, 0.54, crestHeight), 0.10, 1.0);' +
    'let slopeSun = clamp(0.38 + 0.62 * dot(n, sunDir), 0.16, 1.12);let mieFwd = pow(max(0.0, dot(dir, sunDir) * 0.5 + 0.5), 2.4) * (1.0 - badSky * 0.72);let refrPelagic = refract(dir, n, 0.75);' +
    'var volBody = baseDeepWater * selfShadow * slopeSun;if (dist < 95.0) {let sunUnder = normalize(vec3<f32>(sunDir.x * 0.75, max(0.28, sunDir.y), sunDir.z * 0.75));var accScatter = vec3<f32>(0.0);' +
    ' var transVol = 1.0;let absorbK = vec3<f32>(0.54, 0.145, 0.042);for (var vi: i32 = 0; vi < 4; vi = vi + 1) {let dStep = 0.28 + f32(vi) * 0.58;let vp = p + refrPelagic * dStep;' +
    'let rayProj = vp.xz - sunUnder.xz * (dStep / max(0.32, sunUnder.y));let cUv0 = vec2<f32>(rayProj.x, rayProj.y - u.u_time * 9.5) * 0.65 + vec2<f32>(u.u_time * 0.36, -u.u_time * 0.28);' +
    'let cR = pow(max(0.0, clamp((1.0 - abs(noise(cUv0 + vec2<f32>(0.06, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUv0 * 1.35) * 2.0 - 1.0)), 0.0, 1.0)), 2.8);' +
    'let cB = pow(max(0.0, clamp((1.0 - abs(noise(cUv0 - vec2<f32>(0.06, 0.0)) * 2.0 - 1.0)) * (1.0 - abs(noise(OCT_ROT * cUv0 * 1.35) * 2.0 - 1.0)), 0.0, 1.0)), 2.8);' +
    'let shaftCol = vec3<f32>(cR * 0.35, (cR + cB) * 0.58, cB * 1.15) * sunCol * 0.065 * (1.0 - badSky * 0.85);let wZSub = max(0.0, vp.z - 3.42); let wXSub = abs(vp.x + 0.22);' +
    'let subPlume = exp(-pow(abs(wXSub / (1.85 + wZSub * 0.12)), 2.0)) * exp(-wZSub * 0.022) * smoothstep(3.6, 0.2, dStep) * fbm(vec2<f32>(vp.x * 2.2, vp.z * 0.9 - u.u_time * 11.0));' +
    'let stepAtt = exp(-absorbK * 0.58);let inScatter = (baseSssCol * 0.42 + shaftCol + vec3<f32>(0.04, 0.48, 0.68) * subPlume * 0.55) * transVol;accScatter = accScatter + inScatter * (1.0 - stepAtt);' +
    'transVol = transVol * exp(-0.22 * (1.0 + subPlume * 2.5));}volBody = mix(volBody, accScatter + baseDeepWater * transVol * slopeSun, exp(-dist * 0.0085));' +
    '}let waveSss = baseSssCol * (0.04 + 0.52 * smoothstep(0.12, 0.88, crestHeight) * (0.45 + 0.95 * mieFwd));' +
    'var sea = mix(volBody + waveSss, refl * 0.74, clamp(fresnel * mix(0.74, 0.20, polCut) + 0.015, 0.0, 0.88));' +
    'let distRough = clamp(0.022 + (1.0 - exp(-dist * 0.0038)) * 0.14 + (1.0 - currentSlick) * 0.030, 0.018, 0.22);let halfSun = normalize(sunDir - dir);' +
    'let nStretch = normalize(vec3<f32>(n.x * 1.30, n.y, n.z * 0.46));let pathAlign = max(dot(nStretch, halfSun), 0.0);let gA = noise(OCT_ROT * pScroll * 9.5 + vec2<f32>(u.u_time * 1.05, -u.u_time * 0.85));' +
    'let gB = noise(OCT_ROT * OCT_ROT * pScroll * 15.5 + vec2<f32>(-u.u_time * 0.90, u.u_time * 1.15));' +
    'let facetPop = smoothstep(0.68, 0.96, gA * gB * 1.75) * exp(-dist * 0.0045) * (0.35 + 0.65 * smoothstep(0.02, 0.30, windNormSea));' +
    'let diamondSpark = pow(max(0.0, facetPop), 2.4) * pow(max(0.0, pathAlign), 65.0) * 1.95 + pow(max(0.0, facetPop), 3.2) * pow(max(0.0, pathAlign), 18.0) * 0.44;' +
    'let cloudShdSea = calcCloudShadowSea(p, sunDir, u.u_time, u.u_weatherB.y, badSky);' +
    'let oceanBrdf = ggxSeaSpec(n, -dir, sunDir, distRough, 0.020) * 0.44 + pow(max(dot(n, halfSun), 0.0), 520.0) * (0.95 + facetPop * 2.6) + diamondSpark;' +
    'sea = sea * (0.52 + 0.48 * cloudShdSea) + sunCol * cloudShdSea * oceanBrdf * (1.0 - badSky * 0.94) * (1.0 - clamp(u.u_weatherA.z, 0.0, 1.0) * 0.95) * mix(0.76, 0.30, polCut);' +
    'if (hlPower > 0.01 && dist < 56.0) {let toSeaHl = p - hlOri; let dSeaHl = length(toSeaHl); let lSeaHl = -toSeaHl / max(dSeaHl, 0.001);' +
    'let coneSeaHl = smoothstep(0.972, 0.996, dot(-lSeaHl, hlAim)) * 1.85 + smoothstep(0.89, 0.975, dot(-lSeaHl, hlAim)) * 0.24;' +
    'sea = sea + hlCol * ((baseSssCol * 0.55 + vec3<f32>(0.04, 0.14, 0.18)) * max(dot(n, lSeaHl), 0.15) + vec3<f32>(ggxSeaSpec(n, -dir, lSeaHl, distRough, 0.028) * 2.4)) * coneSeaHl / (1.0 + 0.036 * dSeaHl' +
    ' * dSeaHl);}let wakeZ = max(0.0, p.z - 3.42);let wakeMeander = (fbm(vec2<f32>(wakeZ * 0.045, u.u_time * 0.32)) - 0.5) * (0.52 + wakeZ * 0.030) + sin(wakeZ * 0.14 - u.u_time * 1.8) * 0.15;' +
    'let wxRel = (p.x + 0.22) - wakeMeander;let wxAbs = abs(wxRel);let propHalfW = 1.92 + wakeZ * 0.125;' +
    'let kelvinArmX = 2.55 + wakeZ * 0.39 + (fbm(vec2<f32>(wakeZ * 0.08, 2.4)) - 0.5) * (0.35 + wakeZ * 0.024);let wakeWarp = vec2<f32>(wxRel * 2.15 + texN1.r * 1.15, p.z * 0.85 - u.u_time * 13.0);' +
    'let vorW1 = voronoiRockBlock(wakeWarp * 1.65);let laceW2Tex = ridgedFbm(OCT_ROT * wakeWarp * 3.55 + vec2<f32>(u.u_time * 0.45, -u.u_time * 1.9));' +
    'let laceW1 = smoothstep(0.28, 0.03, vorW1.y) * smoothstep(0.06, 0.62, vorW1.x);let laceW2 = smoothstep(0.46, 0.88, laceW2Tex);let wakeLace = clamp(laceW1 * 0.80 + laceW2 * 0.56, 0.0, 1.0);' +
    'let propSwirl = fbm(vec2<f32>(wxRel * 2.8, p.z * 1.05 - u.u_time * 13.5)) * 0.55 + ridgedFbm(vec2<f32>(wxRel * 5.8, p.z * 2.4 - u.u_time * 16.0)) * 0.45;' +
    'let transomBoil = smoothstep(3.6, 0.0, wakeZ) * smoothstep(2.65, 0.2, wxAbs);let centerWash = smoothstep(propHalfW, propHalfW * 0.08, wxAbs) * exp(-wakeZ * 0.015);' +
    'let propCore = clamp(max(centerWash * 1.12, transomBoil * 1.08), 0.0, 1.0);let kelvinBreak = ridgedFbm(vec2<f32>(wxRel * 1.45, p.z * 0.54 - u.u_time * 8.2));' +
    'let kelvinArm = smoothstep(0.52 + wakeZ * 0.062, 0.0, abs(wxAbs - kelvinArmX)) * smoothstep(0.0, 1.4, wakeZ) * exp(-wakeZ * 0.015) * (0.48 + 0.72 * kelvinBreak);var lureSmoke = 0.0;' +
    'let lureXs = array<f32, 4>(-3.6, -1.65, 1.45, 3.4);let lureZs = array<f32, 4>(24.0, 15.5, 17.5, 28.0);for (var li: i32 = 0; li < 4; li = li + 1) {let fli = f32(li); let lx0 = lureXs[li];' +
    ' let lz0 = lureZs[li];let dLz = p.z - lz0;if (dLz > -0.3 && dLz < 14.0) {let breath = smoothstep(-0.2, 0.6, sin(u.u_time * 1.45 + fli * 1.8));' +
    'let zigX = lx0 + sin(dLz * 0.9 - u.u_time * 8.5 + fli) * 0.14;let trailW = 0.08 + max(0.0, dLz) * 0.032;' +
    'let smk = smoothstep(trailW, 0.01, abs(p.x - zigX)) * smoothstep(-0.3, 0.4, dLz) * exp(-max(0.0, dLz) * 0.22) * (0.45 + 0.55 * breath);lureSmoke = max(lureSmoke, smk * (0.55 + 0.45 * wakeLace));' +
    '}}if (u.u_floatA.z > 0.01) {let aspF = u.u_res.x / max(u.u_res.y, 1.0);let spF = vec2<f32>((u.u_floatA.x * 2.0 - 1.0) * aspF, u.u_floatA.y * 2.0 - 1.0);' +
    'let fRaw = normalize(vec3<f32>(spF.x * fovScale, spF.y * fovScale + basePitch, 1.0));let fDir = normalize(vec3<f32>(fRaw.x * cyPan + fRaw.z * syPan, fRaw.y, -fRaw.x * syPan + fRaw.z * cyPan));' +
    'if (fDir.y < -0.02) {let tF = (ori.y + 0.15) / max(0.02, -fDir.y);let pFloat = ori + fDir * clamp(tF, 4.0, 68.0);let dFz = p.z - pFloat.z;' +
    'if (dFz > -0.35 && dFz < 14.0) {let fZig = pFloat.x + sin(dFz * 1.15 - u.u_time * 9.0) * 0.12;let fTrailW = 0.09 + max(0.0, dFz) * 0.036;' +
    'let fSmk = smoothstep(fTrailW, 0.01, abs(p.x - fZig)) * smoothstep(-0.35, 0.35, dFz) * exp(-max(0.0, dFz) * 0.24);lureSmoke = max(lureSmoke, fSmk * (0.62 + 0.38 * wakeLace));' +
    '}}}let aerateMask = clamp(max(max(propCore * 0.98 + kelvinArm * 0.64, transomBoil * 0.98), lureSmoke * 0.85), 0.0, 1.0);' +
    'let coreFoam = propCore * (0.52 + 0.48 * wakeLace) * smoothstep(0.14, 0.68, propSwirl + transomBoil * 0.45);let armFoam = kelvinArm * (0.46 + 0.54 * wakeLace) * smoothstep(0.20, 0.74, propSwirl);' +
    'let spindriftGate = smoothstep(0.38, 0.92, windNormSea) * smoothstep(effAmpSea * 0.22 - 0.16, effAmpSea * 0.78 - 0.14, waveH);' +
    'let spindriftStreak = ridgedFbm(vec2<f32>(pScroll.x * 0.65 - u.u_time * rawWindSea * 0.45, pScroll.y * 4.8 + texN1.g * 2.0));' +
    'let spindrift = spindriftGate * smoothstep(0.46, 0.86, spindriftStreak) * 0.72;let whiteWash = clamp(max(coreFoam * 1.24 + armFoam * 1.15, transomBoil * (0.62 + 0.38 * wakeLace)), 0.0, 0.99);' +
    'let whitecap = smoothstep(effAmpSea * 0.48 - 0.15, effAmpSea * 0.90 - 0.14, waveH) * smoothstep(0.08, 0.65, -n.z + windNormSea * 0.18) * smoothstep(0.24, 0.92, effAmpSea) * clamp(wakeLace * 0.55 + rid' +
    'gedFbm(pScroll * 0.85) * 0.65, 0.0, 1.0);let totalFoam = clamp(max(max(whiteWash, whitecap * 0.94), spindrift), 0.0, 0.99);let bubUv = OCT_ROT * pScroll * 14.0 + texN1.rb * 4.5;' +
    'let bubBase = noise(bubUv);let bubC = bubBase * 0.55 + noise(OCT_ROT * bubUv * 2.1) * 0.45;let microBubble = smoothstep(0.32, 0.86, bubC);' +
    'let foamBumpX = (noise(bubUv + vec2<f32>(0.08, 0.0)) - bubBase) * 2.90;let foamBumpZ = (noise(bubUv + vec2<f32>(0.0, 0.08)) - bubBase) * 2.90;' +
    'let foamN = normalize(vec3<f32>(n.x * 0.45 + foamBumpX * totalFoam, 1.0, n.z * 0.45 + foamBumpZ * totalFoam));let foamShade = 0.78 + 0.24 * max(dot(foamN, sunDir), 0.0) * (1.0 - badSky * 0.6);' +
    'let turqCol = select(vec3<f32>(0.012, 0.40, 0.58), vec3<f32>(0.004, 0.07, 0.13) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let foamBase = select(vec3<f32>(0.97, 0.99, 1.0), vec3<f32>(0.24, 0.32, 0.42) * nightMoonMul, u.u_timeMode > 2.5);let foamCol = foamBase * foamShade * (0.82 + 0.24 * microBubble);' +
    'let aeratedPlume = mix(turqCol, foamCol * 0.70, 0.42);sea = mix(sea, aeratedPlume, aerateMask * 0.68);sea = mix(sea, mix(aeratedPlume, foamCol, smoothstep(0.16, 0.62, totalFoam)), totalFoam);' +
    'let saltAerosol = clamp(0.12 + windNormSea * 0.48 + effAmpSea * 0.16, 0.0, 0.85) * (1.0 - exp(-dist * 0.0022)) * exp(-max(0.0, p.y) * 0.35);' +
    'let mieHazeSea = pow(max(dot(dir, sunDir), 0.0), 5.0) * (1.0 - badSky * 0.85) * (1.0 - exp(-dist * 0.0018));let aeroTint = horSky * 0.92 + sunCol * mieHazeSea * 0.18;' +
    'sea = mix(sea, aeroTint, clamp(saltAerosol * 0.52, 0.0, 0.62));let rainMistSea = clamp(u.u_weatherA.y * 0.48, 0.0, 0.85) * (1.0 - exp(-dist * 0.012)) * (0.72 + 0.28 * fbm(pScroll * 0.06));' +
    'sea = mix(sea, mix(horSky * 0.78, vec3<f32>(0.55, 0.64, 0.72), 0.45), rainMistSea * 0.54);let fogAmtSea = clamp(u.u_weatherA.z + u.u_weatherA.y * 0.16, 0.0, 1.0);' +
    'let seaFogDensity = 0.00062 + pow(max(0.0, fogAmtSea), 1.35) * 0.036;let horizonBlend = clamp(exp(-dist * seaFogDensity) * smoothstep(1550.0, 940.0, dist), 0.0, 1.0);' +
    'let seaFogCol = select(vec3<f32>(0.68, 0.73, 0.78), vec3<f32>(0.032, 0.044, 0.064), u.u_timeMode > 2.5);col = mix(mix(horSky * 0.90, seaFogCol, clamp(fogAmtSea * 1.15, 0.0, 1.0)), sea, horizonBlend);' +
    '}if (preHitD) {let dOri = preDOri; let dDir = preDDir; let tD = preTD; var dMat = preDMat; let rotDeck = preRotDeck; let rDirL = preRDirL;var qD = rotDeck * (dOri + dDir * tD);' +
    'let snapDD = mapOffshoreTrawlDeck3D(qD, &dMat);qD = qD + rDirL * snapDD;var nD = calcOffshoreDeckNormal3D(qD);var mDummy = 0.0;' +
    'let aoD = clamp(mapOffshoreTrawlDeck3D(qD + nD * 0.14, &mDummy) / 0.14, 0.32, 1.0);let macroD = fbm(qD.xz * 6.5 + qD.y * 5.0);let fineD = noise(qD.xz * 68.0 + qD.y * 62.0) - 0.5;' +
    'let saltStreak = fbm(vec2<f32>(qD.x * 16.0, qD.y * 5.5));var albD = vec3<f32>(0.92, 0.94, 0.97) - saltStreak * 0.09 + fineD * 0.025;var specPowD = 88.0; var specStrD = 0.75; var roughB = 0.03;' +
    ' var fresAmt = 0.45;let lightActD = select(select(0.0, 0.72, u.u_timeMode > 1.5), 1.0, u.u_timeMode > 2.5);' +
    'if (dMat > 12.5) {let teakGrainG = fbm(vec2<f32>(qD.x * 12.0 + qD.y * 4.0, qD.z * 140.0 + qD.y * 120.0));' +
    'albD = mix(vec3<f32>(0.50, 0.28, 0.11), vec3<f32>(0.68, 0.40, 0.17), teakGrainG * 0.72 + macroD * 0.28);specPowD = 136.0; specStrD = 1.45; roughB = 0.04; fresAmt = 0.65;' +
    'nD = normalize(nD + vec3<f32>((teakGrainG - 0.5) * 0.05, 0.0, (teakGrainG - 0.5) * 0.08));} else if (dMat > 11.5) {albD = vec3<f32>(0.14, 0.17, 0.22) - macroD * 0.05;' +
    'if (qD.y > -1.17 && qD.y < -1.14) { albD = vec3<f32>(0.86, 0.36, 0.12); }roughB = 0.16; fresAmt = 0.18;} else if (dMat > 10.5) {albD = vec3<f32>(0.03, 0.38, 0.68) - macroD * 0.05;' +
    'if (abs(qD.y + 1.25) < 0.015) { albD = vec3<f32>(0.88, 0.92, 0.96); }specPowD = 78.0; specStrD = 0.65; fresAmt = 0.42;' +
    '} else if (dMat > 9.5) {albD = mix(vec3<f32>(0.18, 0.22, 0.28), vec3<f32>(1.0, 0.90, 0.62), lightActD);specPowD = 140.0; specStrD = 1.40; fresAmt = 0.60;' +
    '} else if (dMat > 8.5) {albD = vec3<f32>(0.96, 0.36, 0.08) - macroD * 0.06; roughB = 0.12; fresAmt = 0.12;} else if (dMat > 7.5) {let grainVinyl = noise(qD.xz * 140.0 + qD.y * 120.0) - 0.5;' +
    'let stitch = smoothstep(0.88, 0.98, sin(qD.x * 120.0) * cos(qD.z * 120.0));albD = vec3<f32>(0.94, 0.96, 0.98) - macroD * 0.05 - stitch * 0.10;specPowD = 42.0; specStrD = 0.48; roughB = 0.14;' +
    ' fresAmt = 0.25;nD = normalize(nD + vec3<f32>(grainVinyl * 0.18, grainVinyl * 0.10, -grainVinyl * 0.18));} else if (dMat > 6.5) {albD = vec3<f32>(0.96, 0.74, 0.16); specPowD = 130.0; specStrD = 1.40;' +
    ' fresAmt = 0.70;} else if (dMat > 5.5) {albD = mix(vec3<f32>(0.02, 0.36, 0.68), vec3<f32>(0.24, 0.72, 0.94), 0.5 + 0.5 * sin(qD.x * 32.0 + u.u_time * 3.0));specPowD = 140.0; specStrD = 1.45;' +
    ' fresAmt = 0.75;} else if (dMat > 4.5) {let brushMetal = sin(qD.x * 220.0 + qD.y * 180.0) * 0.04;albD = vec3<f32>(0.80, 0.86, 0.92) + brushMetal; specPowD = 160.0; specStrD = 1.75; roughB = 0.01;' +
    ' fresAmt = 0.85;} else if (dMat > 3.5) {albD = vec3<f32>(0.84, 0.88, 0.92) - macroD * 0.09; fresAmt = 0.38;} else if (dMat > 2.5) {albD = vec3<f32>(0.05, 0.24, 0.56) - macroD * 0.06; fresAmt = 0.48;' +
    '} else if (dMat > 1.5) {let boardIdx = floor(qD.z * 22.0);let boardTone = 0.80 + 0.24 * hash21(vec2<f32>(boardIdx, 3.1));let woodFiber = noise(vec2<f32>(qD.x * 24.0 + boardIdx * 9.0, qD.z * 240.0));' +
    'let caulkZ = smoothstep(0.058, 0.0, abs(fract(qD.z * 22.0) - 0.5));let caulkX = smoothstep(0.024, 0.0, abs(fract(qD.x * 4.5 + boardIdx * 0.5) - 0.5));let caulkMask = max(caulkZ, caulkX * 0.75);' +
    'let teakDry = vec3<f32>(0.58, 0.35, 0.16) * boardTone * (0.86 + woodFiber * 0.24);albD = mix(teakDry, vec3<f32>(0.07, 0.04, 0.02), caulkMask * 0.92);' +
    'let surgeReach = 2.55 - clamp(offStorm * 0.65 + slamHit * 0.85, 0.0, 1.35);let deckFlood = smoothstep(surgeReach - 0.35, surgeReach + 0.45, qD.z) * clamp(offStorm * 0.55 + slamHit * 0.95, 0.0, 1.0);' +
    'let wetPatch = clamp(max(smoothstep(0.38, 0.68, fbm(qD.xz * 2.6 + 1.4)), deckFlood * 1.15), 0.0, 1.0);albD = mix(albD, albD * 0.46, wetPatch * 0.82);' +
    'let deckFoam = deckFlood * smoothstep(0.28, 0.76, fbm(vec2<f32>(qD.x * 3.8, qD.z * 4.5 + u.u_time * 3.2)) * 0.6 + ridgedFbm(qD.xz * 7.5) * 0.4);' +
    'albD = mix(albD, vec3<f32>(0.94, 0.98, 1.0), clamp(deckFoam * 0.88, 0.0, 0.88));specPowD = mix(32.0, 135.0, wetPatch); specStrD = mix(0.28, 1.35, wetPatch); fresAmt = mix(0.14, 0.72, wetPatch);' +
    ' roughB = 0.12;nD = normalize(nD + vec3<f32>((woodFiber - 0.5) * 0.16, -caulkMask * 0.22, (woodFiber - 0.5) * 0.16));' +
    '} else {let panelSeamX = smoothstep(0.016, 0.0, abs(fract(qD.x * 0.75 + 0.5) - 0.5)) * smoothstep(-1.42, -1.02, qD.y);' +
    'let panelSeamY = smoothstep(0.012, 0.0, abs(qD.y + 1.34)) * smoothstep(1.85, 0.1, abs(qD.x));' +
    'let scupperHole = smoothstep(0.042, 0.022, length(vec2<f32>(abs(qD.x) - 1.56, qD.y + 1.38))) * step(3.25, qD.z);' +
    'let drainStain = smoothstep(0.06, 0.0, abs(abs(qD.x) - 1.56)) * smoothstep(-1.38, -1.52, qD.y) * step(3.25, qD.z) * 0.35;' +
    'let antiSlip = smoothstep(0.35, 0.75, sin(qD.x * 260.0) * cos(qD.z * 260.0)) * smoothstep(0.85, 0.98, nD.y);let frpWave = (fbm(qD.xz * 3.8 + qD.y * 4.2) - 0.5) * 0.055;' +
    'albD = albD * (1.0 - max(panelSeamX, panelSeamY) * 0.38 - scupperHole * 0.78 - drainStain - antiSlip * 0.08);specPowD = mix(118.0, 46.0, antiSlip); specStrD = mix(1.15, 0.45, antiSlip);' +
    ' fresAmt = mix(0.58, 0.22, antiSlip);nD = normalize(nD + vec3<f32>(frpWave - panelSeamX * 0.18, -panelSeamY * 0.18, frpWave * 0.8));' +
    '}nD = normalize(nD + vec3<f32>(fineD * roughB, fineD * roughB * 0.5, -fineD * roughB));let aoD3 = calcOffshoreDeckAO3D(qD, nD);let shdD3 = calcOffshoreDeckShadow3D(qD + nD * 0.025, sunDir, badSky);' +
    'let sprayWetD = clamp(smoothstep(-0.85, -1.52, qD.y) * (0.45 + offStorm * 0.55) + smoothstep(0.10, 0.85, max(u.u_weatherA.y, u.u_weatherA.w)) * 0.85, 0.0, 1.0);' +
    'albD = mix(albD, albD * 0.72, sprayWetD * 0.45);let roughEffD = mix(clamp(1.05 - specPowD / 170.0, 0.08, 0.75), 0.06, sprayWetD * 0.75);' +
    'let f0EffD = mix(0.04 + fresAmt * 0.14, 0.82, step(4.5, dMat) * step(dMat, 5.5));let cosVD = max(dot(nD, -rDirL), 0.0);' +
    'let fresD = (f0EffD + (1.0 - f0EffD) * pow(max(0.0, 1.0 - cosVD), 5.0)) * mix(0.28, 0.55, sprayWetD);let vLampD = vec3<f32>(-1.00, -0.45, 3.35) - qD; let dLampD = length(vLampD);' +
    'let deckLit = vec3<f32>(1.0, 0.86, 0.52) * max(dot(nD, vLampD / max(0.01, dLampD)), 0.0) * exp(-dLampD * 0.75) * 1.65 * lightActD;let diffD = max(dot(nD, sunDir), 0.0);' +
    'let specD = ggxSpecDeck(nD, -rDirL, sunDir, roughEffD, f0EffD) * (0.28 + 0.72 * shdD3) * (1.0 - badSky * 0.82);' +
    'let lScaleD = select(1.0, 0.32 * nightMoonMul, u.u_timeMode > 2.5) * (1.0 - badSky * 0.34);' +
    'let skyFillD = mix(vec3<f32>(0.34, 0.42, 0.52), horSky * 0.62 + vec3<f32>(0.22, 0.25, 0.28), 0.5 + 0.5 * nD.y);' +
    'let wakeBounceD = select(vec3<f32>(0.04, 0.42, 0.64), vec3<f32>(0.01, 0.08, 0.14) * nightMoonMul, u.u_timeMode > 2.5) * smoothstep(2.4, 3.55, qD.z) * smoothstep(-0.75, -1.55, qD.y);' +
    'let seaBounceD = (baseSssCol * 0.75 + wakeBounceD * 0.85) * (1.0 - max(nD.y, 0.0)) * smoothstep(-0.5, -1.6, qD.y);let directSunD = sunCol * diffD * (0.26 + 0.74 * shdD3) * 0.24;' +
    'let envReflD = getUnifiedSky(reflect(rDirL, nD), sunDir, u.u_timeMode, badSky, u.u_time, u.u_weatherB.y, true);let isWorkLamp = (dMat > 9.5 && dMat < 10.5 && lightActD > 0.3);' +
    'col = select(albD * ((skyFillD + seaBounceD + directSunD) * aoD3 * lScaleD + deckLit) + envReflD * fresD * lScaleD + sunCol * specD * 0.28 * lScaleD, albD * 2.6, isWorkLamp);' +
    'if (hlPower > 0.01 && !isWorkLamp) {let spotOff = smoothstep(0.90, 0.994, dot(rDirL, hlAim));let diffOff = max(dot(nD, -rDirL), 0.0) * 0.75 + 0.25;col = col + albD * hlCol * 0.28 * spotOff * diffOff;' +
    '}}let maxSolidT = select(120.0, preTD, preHitD);let rawWindSp = abs(u.u_weatherB.y);let effAmpSp = max(u.u_waveAmp, pow(max(0.0, clamp(rawWindSp / 20.0, 0.0, 1.0)), 1.65) * 1.45);' +
    'if (effAmpSp > 0.22 && dir.y < 0.26 && dir.z > 0.12) {let sprayInt = clamp((effAmpSp - 0.22) / 1.25 + slamHit * 0.95, 0.0, 1.85);' +
    'let mieSunSp = pow(max(dot(dir, sunDir), 0.0), 5.0) * (1.0 - badSky * 0.82);let mistBaseCol = select(mix(horSky * 0.82, vec3<f32>(0.97, 0.99, 1.0), 0.76) + sunCol * (0.16 + mieSunSp * 0.48), vec3<f32>' +
    '(0.16, 0.24, 0.36) * nightMoonMul, u.u_timeMode > 2.5);let zPlanesSp = array<f32, 3>(4.45, 5.35, 6.45);for (var spL: i32 = 0; spL < 3; spL = spL + 1) {let fSp = f32(spL); let zPlane = zPlanesSp[spL];' +
    'let tSp = (zPlane - ori.z) / max(0.14, dir.z);if (tSp > 0.6 && tSp < maxSolidT + 0.55) {let wSp = ori + dir * tSp;let sideGauss = exp(-pow(abs((wSp.x + 0.22) / 2.25), 2.0));' +
    'if (sideGauss > 0.02 && wSp.y > -1.2 && wSp.y < 3.2) {let burstWave = sin(wSp.x * 1.35 + fSp * 2.1 + u.u_time * 1.85) * 0.5 + 0.5;let arcT = fract(u.u_time * (0.62 + fSp * 0.11) + fSp * 0.37);' +
    'let burstEnv = smoothstep(0.0, 0.22, arcT) * pow(max(0.0, 1.0 - smoothstep(0.20, 0.94, arcT)), 1.35) * smoothstep(0.18, 0.65, sprayInt) * sideGauss * (0.45 + 0.55 * burstWave);' +
    'if (burstEnv > 0.02) {let baseH = -0.55 + boatHeave * 0.32;let apexH = (0.48 + sprayInt * 1.35) * (0.65 + 0.35 * burstWave) * (arcT * (1.42 - arcT * 0.85));let relY = wSp.y - baseH;' +
    'let hNorm = clamp(relY / max(0.22, apexH), 0.0, 1.25);let windShear = u.u_weatherB.y * 0.075 * pow(max(0.0, relY), 1.15);let fanX = wSp.x - windShear;' +
    'let jetCoord = vec2<f32>(fanX * (3.6 + fSp * 0.5) - relY * 0.45, relY * 0.95 - arcT * 3.1);let sheetFingers = ridgedFbm(jetCoord) * 0.64 + ridgedFbm(OCT_ROT * jetCoord * 2.3) * 0.36;' +
    'let tearMask = smoothstep(mix(0.64, 0.34, burstEnv * sprayInt), 0.90, sheetFingers);let microGrid = vec2<f32>(fanX * 26.0 - relY * 5.2, relY * 5.8 - arcT * 11.5);let mCell = floor(microGrid);' +
    ' let mRnd = hash21(mCell + fSp * 13.7);let mOff = fract(microGrid) - 0.5 - (vec2<f32>(hash21(mCell + 1.9), hash21(mCell + 6.4)) - 0.5) * 0.5;' +
    'let microPin = smoothstep(0.16, 0.02, length(mOff * vec2<f32>(1.5, 0.45))) * step(0.56, mRnd) * smoothstep(0.28, 0.70, sheetFingers);' +
    'let jetAlpha = (tearMask * 0.72 + microPin * 0.78) * smoothstep(1.10, 0.04, hNorm) * smoothstep(-0.08, 0.14, relY) * burstEnv;let hlSpCos = dot(normalize(wSp - hlOri), hlAim);' +
    'let hlSpAdd = hlCol * smoothstep(0.95, 0.995, hlSpCos) * 1.6 / (1.0 + 0.04 * tSp * tSp);col = mix(col, mistBaseCol + hlSpAdd, clamp(jetAlpha, 0.0, 0.84));' +
    '}}}}}if (!preHitD && farFogVisW > 0.15 && dir.y > -0.02 && dir.y < 0.14 && u.u_timeMode <= 2.5 && badSky < 0.72) {for (var bi: i32 = 0; bi < 7; bi = bi + 1) {let fbi = f32(bi);' +
    'let bCycle = fract(u.u_time * (0.022 + fbi * 0.003) + fbi * 0.17);let bx = -1.6 + bCycle * 3.2 + sin(u.u_time * 0.7 + fbi * 2.1) * 0.12;' +
    'let by = 0.018 + fbi * 0.009 + sin(u.u_time * 1.1 + fbi * 1.7) * 0.008;let dBird = vec2<f32>((wSpX - bx) * 1.2, (dir.y - by) * 2.2);' +
    'if (length(dBird) < 0.028) {let flap = sin(u.u_time * (7.5 + fbi * 0.6) + fbi * 3.0) * 0.45;let wingSpan = 0.016 - fbi * 0.001;let wx = abs(dBird.x);' +
    'let wingY = pow(max(0.0, wx / max(0.004, wingSpan)), 1.4) * 0.006 * flap;if (wx < wingSpan && abs(dBird.y - wingY) < 0.0011) {let birdCol = mix(vec3<f32>(0.12, 0.15, 0.20), vec3<f32>(0.92, 0.94, 0.96)' +
    ', smoothstep(0.0, wingSpan * 0.5, wx));col = mix(col, birdCol, (1.0 - badSky) * 0.85);}}}}if (u.u_weatherA.y > 0.05) {let rainAmt = clamp(u.u_weatherA.y, 0.0, 2.0);' +
    'let rCol = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
    'let squallBand = smoothstep(0.32, 0.82, fbm(vec2<f32>(wSpX * 2.4 - u.u_time * u.u_weatherB.y * 0.035 + dir.y * 1.8, dir.y * 1.6))) * smoothstep(0.28, -0.02, dir.y) * smoothstep(-0.35, -0.02, dir.y);' +
    'col = mix(col, rCol * 0.85, clamp(squallBand * rainAmt * 0.34, 0.0, 0.48));}let sunGlare = pow(max(dot(dir, sunDir), 0.0), 6.0) * (1.0 - badSky * 0.85) * select(0.08, 0.16, u.u_timeMode > 0.5 && u.u_t' +
    'imeMode < 2.5);col = max(col + sunCol * sunGlare, vec3<f32>(0.0));let solidHitDist = select(999.0, preTD, preHitD);return vec4<f32>(col, solidHitDist);}';

  // 原本 SPOT 4 の Three.js 側の色調 (AgX 露出0.90) で出したい明るさから、本作の色調補正を通す前の値を逆算する
  var CAPE_TONE_WGSL =
    'fn capeTone(lin: vec3<f32>) -> vec3<f32> {' +
      'let v = clamp((log2(max(lin * 0.90, vec3<f32>(1e-6))) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0)); let v2 = v * v; let v4 = v2 * v2;' +
      'let d = clamp(15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232, vec3<f32>(0.0), vec3<f32>(1.0));' +
      'let y = dot(d, vec3<f32>(0.2126, 0.7152, 0.0722)); let s = vec3<f32>(y) + (d - vec3<f32>(y)) / (u.u_postParams.z + clamp(u.u_polarized, 0.0, 1.0) * 0.14);' +
      'let l = log(clamp(s, vec3<f32>(0.02), vec3<f32>(0.85)));' +
      'return exp(vec3<f32>(1.3722) + l * (vec3<f32>(2.6072) + l * (vec3<f32>(0.7345) + l * 0.08885))) / max(0.2, u.u_waterSssPost.w);' +
    '}';

  var OVERLAY_WGSL_SRC =
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;' +
    '@group(0) @binding(1) var u_hdrBg: texture_2d<f32>;' +
    '@group(0) @binding(2) var u_noiseTex: texture_2d<f32>;' +
    '@group(0) @binding(3) var u_noiseSamp: sampler;' +
    '@group(0) @binding(4) var u_texThree: texture_2d<f32>;' +
    '@group(0) @binding(5) var u_linSamp: sampler;' +
    'struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32>, @location(1) v_texUv: vec2<f32> };' +
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
      'var pts = array<vec2<f32>, 6>(' +
        'vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),' +
        'vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)' +
      ');' +
      'let p = pts[vid]; var out: VsOut;' +
      'out.pos = vec4<f32>(p, 0.0, 1.0);' +
      'out.v_uv = p * 0.5 + 0.5;' +
      'out.v_texUv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);' +
      'return out;' +
    '}' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123); }' +
    'fn noise(p: vec2<f32>) -> f32 { return textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).r; }' +
    'fn fbm(p: vec2<f32>) -> f32 {' +
      'let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;' +
      'return 0.5 * t0.r + 0.25 * noise(mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p) + 0.125 * t0.g;' +
    '}' +
    'fn ridgedFbm(p: vec2<f32>) -> f32 {' +
      'let t0 = textureSampleLevel(u_noiseTex, u_noiseSamp, (p + 0.5) * 0.00048828125, 0.0).rg;' +
      'let n0 = 1.0 - abs(t0.r * 2.0 - 1.0); let n1 = 1.0 - abs(t0.g * 2.0 - 1.0);' +
      'return 0.62 * n0 * n0 + 0.38 * n1 * n1;' +
    '}' +
    CAPE_TONE_WGSL +
    '@fragment fn fs_overlay(in: VsOut) -> @location(0) vec4<f32> {' +
      'let uv = clamp(in.v_uv, vec2<f32>(0.001), vec2<f32>(0.999));' +
      'let texUv = clamp(in.v_texUv, vec2<f32>(0.001), vec2<f32>(0.999));' +
      // ① 背景HDR + ② Three.js魚群・植生・遮蔽メッシュ合成 (SPOT 8 sampleMergedHDR 方式)
      'let bgSample = textureSampleLevel(u_hdrBg, u_linSamp, texUv, 0.0);' +
      'let solidDist = bgSample.a;' +
      'let maxSolidT = clamp(solidDist, 0.5, 120.0);' +
      // SPOT 5 広角レンズ歪み: ピンホール描画のThree.js層を背景と同じ歪みで参照 (他SPOTは係数0.0)
      'let asp = u.u_res.x / max(u.u_res.y, 1.0);' +
      'let sp = vec2<f32>((uv.x * 2.0 - 1.0) * asp, uv.y * 2.0 - 1.0);' +
      'let lensK = 1.0 - select(0.0, 0.036, abs(u.u_spotIdx - 5.0) < 0.2) * dot(sp, sp);' +
      'let threeUv = vec2<f32>(0.5) + (texUv - vec2<f32>(0.5)) * lensK;' +
      'let tS = textureSampleLevel(u_texThree, u_linSamp, threeUv, 0.0);' +
      'let tAlpha = clamp(tS.a, 0.0, 1.0);' +
      // SPOT 5 は原本Three.js側AgX(露出0.88)の階調へ一致させる補正カーブ (木・水草の黒つぶれ防止)
      'let isBrookOv = (abs(u.u_spotIdx - 5.0) < 0.2);' +
      'let isAbyssOv = (u.u_spotParams[2].w > 0.5 && u.u_spotParams[2].w < 1.5);' + // SPOT 8 (PC・原本の木): 原本 sampleMergedHDR の階調
      'var tLift = pow(max(tS.rgb, vec3<f32>(0.0)), vec3<f32>(select(select(0.92, 0.82, isAbyssOv), 0.697, isBrookOv))) * pow(max(1e-4, tAlpha), select(select(0.12, 0.18, isAbyssOv), 0.30, isBrookOv)) * select(select(1.28, 2.35, isAbyssOv), 2.15, isBrookOv);' +
      'if (u.u_spotParams[2].w > 1.5 && tAlpha > 0.004) { tLift = capeTone(pow(clamp(tS.rgb / tAlpha, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2))) * tAlpha; }' +
      'var col = bgSample.rgb * (1.0 - tAlpha) + tLift;' +
      // 共通カメラ・ライト情報 (JS事前ベイク値)
      'let fovScale = u.u_camPosFov.w;' +
      'let camPanYaw = u.u_camAim.x; let basePitch = u.u_camAim.y;' +
      'let ori = u.u_camPosFov.xyz;' +
      // 背景と同じ広角のゆがみを視線にも掛ける (雨・雪・光の筋の前後関係を合わせる)
      'let wideK = select(select(0.0, 0.036, abs(u.u_spotIdx - 5.5) < 0.8), 0.042, abs(u.u_spotIdx) < 0.2 || abs(u.u_spotIdx - 4.0) < 0.2);' +
      'let rayK = 1.0 - wideK * dot(sp, sp);' +
      'let rawDir = normalize(vec3<f32>(sp.x * rayK * fovScale, sp.y * rayK * fovScale + basePitch, 1.0));' +
      'let cyPan = cos(camPanYaw); let syPan = sin(camPanYaw);' +
      'let dir = normalize(vec3<f32>(rawDir.x * cyPan + rawDir.z * syPan, rawDir.y, -rawDir.x * syPan + rawDir.z * cyPan));' +
      'let hlOri = ori + vec3<f32>(0.0, 0.12, 0.05);' +
      'let hlAim = u.u_hlWorld.xyz;' +
      'let hlPower = u.u_hlWorld.w;' +
      'let hlCol = vec3<f32>(1.08, 1.00, 0.90) * hlPower;' +
      'let horSky = u.u_skyHorizon.rgb;' +
      'let badSky = u.u_skyZenith.w;' +
      'let nightMoonMul = u.u_sunColor.w;' +
      'let isLakeMagma = (u.u_spotParams[0].w > 0.5);' +
      'let isLakeAny = (u.u_spotParams[1].x > 0.5);' +
      'let isLakeAbyss = (abs(u.u_spotIdx - 8.0) < 0.2);' +
      'let pureFogOv = select(u.u_weatherA.z, 0.0, u.u_weatherA.z > 1.5);' +
      // ③-A ヘッドライト大気ビーム (SPOT 0 方式)
      'if (hlPower > 0.01) {' +
        'let beamAlign = max(dot(dir, hlAim), 0.0);' +
        'let airDensity = 0.008 + pureFogOv * 0.022 + u.u_weatherA.y * 0.016 + u.u_weatherB.x * 0.020;' +
        'let beamVol = (pow(beamAlign, 140.0) * 0.65 + pow(beamAlign, 36.0) * 0.12) * airDensity * smoothstep(0.6, 3.8, maxSolidT);' +
        'col = col + hlCol * beamVol;' +
      '}' +
      // ③-B ヘッドライト反射 4層雨 (SPOT 0 方式・マグマ湖除外)
      'if (u.u_weatherA.y > 0.05 && !isLakeMagma) {' +
        'let rainAmt = clamp(u.u_weatherA.y, 0.0, 2.0); let isStormR = smoothstep(0.9, 1.5, rainAmt);' +
        'let rCol = select(mix(horSky * 0.72, vec3<f32>(0.86, 0.92, 0.98), 0.45), vec3<f32>(0.14, 0.22, 0.34) * nightMoonMul, u.u_timeMode > 2.5);' +
        'var rainGlint = 0.0;' +
        'for (var rl: i32 = 0; rl < 4; rl = rl + 1) {' +
          'let frl = f32(rl); let tR = 2.4 + frl * 3.2;' +
          'if (tR < maxSolidT) {' +
            'let wR = ori + dir * tR;' +
            'let gustSkew = u.u_weatherB.y * 0.055 * (1.0 + 0.25 * sin(wR.x * 0.7 + u.u_time * 1.8));' +
            'let rUv = vec2<f32>((wR.x + wR.y * gustSkew) * mix(16.0, 34.0, frl / 3.0) + frl * 19.3, wR.y * mix(1.8, 3.8, frl / 3.0) + u.u_time * mix(19.0, 13.0, frl / 3.0));' +
            'let rCell = floor(rUv); let rRnd = hash21(rCell + vec2<f32>(frl * 13.1, 5.7));' +
            'if (rRnd > mix(0.92, 0.66, clamp(rainAmt * 0.55, 0.0, 1.0))) {' +
              'let jitX = (hash21(rCell + 2.3) - 0.5) * 0.65;' +
              'let dashStart = hash21(rCell + 8.1) * 0.45; let dashLen = 0.22 + hash21(rCell + 4.7) * 0.32;' +
              'let fy = (fract(rUv.y) - dashStart) / dashLen;' +
              'let inDash = smoothstep(0.0, 0.25, fy) * smoothstep(1.0, 0.65, fy) * step(0.0, fy) * step(fy, 1.0);' +
              'let fx = smoothstep(mix(0.075, 0.045, frl / 3.0), 0.008, abs(fract(rUv.x) - 0.5 - jitX));' +
              'rainGlint = rainGlint + fx * inDash * mix(0.26, 0.08, frl / 3.0) * (0.4 + 0.6 * fract(rRnd * 31.7));' +
            '}' +
          '}' +
        '}' +
        'let hlRainAdd = hlCol * pow(max(dot(dir, hlAim), 0.0), 42.0) * 1.6;' +
        'col = col + (rCol + hlRainAdd) * clamp(rainGlint * (0.85 + isStormR * 0.85), 0.0, 0.65);' +
      '}' +
      // ③-C ヘッドライト反射 6層雪 (SPOT 0 方式・マグマ湖除外)
      'if (u.u_weatherB.x > 0.05 && !isLakeMagma) {' +
        'let snowDensity = clamp(u.u_weatherB.x * 0.65, 0.15, 1.0);' +
        'let snowBaseCol = select(mix(horSky * 0.85, vec3<f32>(0.96, 0.98, 1.0), 0.68), vec3<f32>(0.22, 0.28, 0.40) * nightMoonMul, u.u_timeMode > 2.5);' +
        'let snowScales = array<f32, 6>(4.3, 6.7, 9.8, 13.9, 18.7, 24.3);' +
        'let snowDepths = array<f32, 6>(1.7, 3.1, 5.2, 8.1, 11.8, 16.5);' +
        'for (var sl: i32 = 0; sl < 6; sl = sl + 1) {' +
          'let fl = f32(sl); let tLayer = snowDepths[sl] / max(0.22, dir.z);' +
          'if (tLayer < maxSolidT) {' +
            'let wPos = ori + dir * tLayer;' +
            'let angR = fl * 0.6180339 * 3.14159; let ca = cos(angR); let sa = sin(angR);' +
            'let rotP = vec2<f32>(wPos.x * ca - wPos.y * sa, wPos.x * sa + wPos.y * ca);' +
            'let swX = sin(u.u_time * 1.25 + fl * 1.9 + wPos.y * 1.1) * 0.32 + cos(u.u_time * 0.75 + wPos.x * 0.9) * 0.18;' +
            'let gUv = vec2<f32>(rotP.x - u.u_time * u.u_weatherB.y * 0.22 - swX, rotP.y + u.u_time * mix(1.15, 0.58, fl / 5.0)) * snowScales[sl];' +
            'let cell = floor(gUv); let rnd = hash21(cell + vec2<f32>(fl * 23.7, fl * 13.1));' +
            'if (rnd > mix(0.93, 0.66, snowDensity)) {' +
              'let jit = vec2<f32>(hash21(cell + 1.9), hash21(cell + 6.1)) - 0.5;' +
              'let dFlake = length(fract(gUv) - 0.5 - jit * 0.78);' +
              'let fRad = mix(0.14, 0.045, fl / 5.0) * (0.55 + 0.75 * fract(rnd * 41.3));' +
              'let fBlur = mix(0.11, 0.025, fl / 5.0);' +
              'let alphaF = smoothstep(fRad + fBlur, max(0.005, fRad - fBlur), dFlake) * mix(0.45, 0.75, fl / 5.0) * (0.5 + 0.5 * fract(rnd * 17.9));' +
              'let hlFlakeCos = dot(normalize(wPos - hlOri), hlAim);' +
              'let hlFlakeBoost = hlPower * (smoothstep(0.970, 0.996, hlFlakeCos) * 2.8 + smoothstep(0.90, 0.975, hlFlakeCos) * 0.45) / (1.0 + 0.045 * tLayer * tLayer);' +
              'col = mix(col, snowBaseCol + hlCol * hlFlakeBoost, clamp(alphaF, 0.0, 0.65));' +
            '}' +
          '}' +
        '}' +
      '}' +
      // ③-D 雷フラッシュ (SPOT 7 火山雷は赤橙系)
      'if (u.u_weatherA.w > 0.1) {' +
        'let boltCycle = fract(u.u_time * 0.23);' +
        'let boltFlash = smoothstep(0.92, 0.95, boltCycle) * (1.0 - smoothstep(0.96, 1.0, boltCycle)) * (0.6 + 0.4 * sin(u.u_time * 58.0));' +
        'let boltSky = exp(-length(vec2<f32>(atan2(dir.x, max(1e-4, dir.z)) - 0.16, dir.y - 0.18)) * 3.8);' +
        'let boltTint = select(vec3<f32>(0.76, 0.85, 1.0), vec3<f32>(1.0, 0.42, 0.18), isLakeMagma);' +
        'col = col + boltTint * boltFlash * boltSky * u.u_weatherA.w * 2.2;' +
      '}' +
      // ③-E WGSL 手元釣り具オーバーレイ (母艦 fishing.txt の rodA/B, floatA, fishA/B を直接描画)
      'if (u.u_rodB.w > 0.5) {' +
        'var envTint = vec3<f32>(0.94, 0.96, 0.98);' +
        'if (isLakeMagma) { envTint = vec3<f32>(1.10, 0.72, 0.52); }' +
        'else if (u.u_timeMode > 2.5) { envTint = vec3<f32>(0.22, 0.28, 0.40); }' +
        'else if (u.u_timeMode > 1.5) { envTint = vec3<f32>(0.82, 0.54, 0.38); }' +
        'else if (u.u_timeMode > 0.5) { envTint = vec3<f32>(0.88, 0.76, 0.66); }' +
        'envTint = envTint * (1.0 - badSky * 0.38) + vec3<f32>(0.75, 0.82, 0.92) * min(0.65, u.u_camAim.w * 0.32);' +
        // マップごとに違う露出を打ち消し、同じ道具はどのマップでも同じ明るさにする
        'let gearK = select(select(1.20, 1.28, u.u_timeMode > 0.5), 1.13, u.u_timeMode > 2.5) / max(0.2, u.u_waterSssPost.w);' +
        'envTint = envTint * gearK;' +
        // ウキ・仕掛け12種描画。着水中 (道糸のゆるみが0より大きい) だけ、地形の裏に隠れる判定・波紋・水面の反射を行う
        'let inWater = (u._pad0.y > 0.005);' +
        'let floatBgA = textureSampleLevel(u_hdrBg, u_linSamp, vec2<f32>(clamp(u.u_floatA.x, 0.001, 0.999), clamp(1.0 - u.u_floatA.y, 0.001, 0.999)), 0.0).a;' +
        'let fSp = (u.u_floatA.xy * 2.0 - 1.0) * vec2<f32>(asp, 1.0); let fRay = vec3<f32>(fSp * (1.0 - wideK * dot(fSp, fSp)) * fovScale + vec2<f32>(0.0, basePitch), 1.0);' +
        'let floatDist = (ori.y - u.u_waterDeep.w) * length(fRay) / max(0.004, -fRay.y);' +
        'let hasLand = (abs(u.u_spotIdx) < 0.2 || abs(u.u_spotIdx - 4.0) < 0.2 || abs(u.u_spotIdx - 6.0) < 0.2);' + // 地形の距離が正確なマップ (復元済み)
        'let landHides = (hasLand && inWater && u.u_floatShape < 9.5 && floatBgA < floatDist * 0.85);' +
        'let subPack = u.u_lightB.w - floor(u.u_lightB.w * 0.1) * 10.0;' +
        'let efGreenLed = (subPack >= 1.5);' +
        'let floatSubmerge = clamp(subPack - select(0.0, 2.0, efGreenLed), 0.0, 1.0);' +
        'if (u.u_floatA.z > 0.01 && !landHides) {' +
          'let fUv = u.u_floatA.xy - vec2<f32>(0.0, floatSubmerge * 0.022 * u.u_floatA.z); let fSc = u.u_floatA.z; let fTilt = u.u_floatA.w;' +
          'let df = (uv - fUv) * vec2<f32>(asp, 1.0) / max(0.25, fSc);' +
          'let cs = cos(fTilt); let sn = sin(fTilt);' +
          'let rf = vec2<f32>(df.x * cs - df.y * sn, df.x * sn + df.y * cs);' +
          'let fShape = round(u.u_floatShape);' +
          'let ledOn = (u.u_lightB.z > 0.1); let isStick = (abs(fShape - 3.0) < 0.2 || abs(fShape - 8.0) < 0.2);' +
          'let ledMain = select(vec3<f32>(1.0, 0.24, 0.14), vec3<f32>(0.18, 1.0, 0.48), efGreenLed);' +
          'let ledSub = select(vec3<f32>(1.0, 0.56, 0.12), vec3<f32>(0.62, 1.0, 0.24), efGreenLed);' +
          'var fW = 0.0; var fTopY = 0.018; var fBotY = -0.014;' +
          'if (isStick) {' +
            'fW = 0.0034; fTopY = 0.044; fBotY = -0.015;' +
          '} else if (abs(fShape - 6.0) < 0.2) {' +
            'fW = mix(0.0022, 0.0058, smoothstep(0.046, 0.010, abs(rf.y - 0.006))); fTopY = 0.048; fBotY = -0.018;' +
          '} else if (abs(fShape - 5.0) < 0.2 || abs(fShape - 9.0) < 0.2) {' +
            'fW = mix(0.0025, 0.0085, sin(clamp((rf.y + 0.016) / 0.036, 0.0, 1.0) * 3.14159)); fTopY = 0.020; fBotY = -0.016;' +
          '} else if (abs(fShape - 7.0) < 0.2) {' +
            'fW = 0.0095; fTopY = 0.016; fBotY = -0.016;' +
          '} else if (fShape > 9.5) {' +
            'fW = mix(0.004, 0.0105, clamp((rf.y + 0.014) / 0.026, 0.0, 1.0)); fTopY = 0.012; fBotY = -0.014;' +
          '} else if (fShape < 2.5) {' +
            'fTopY = 0.026; fBotY = -0.014;' +
            'fW = select(mix(0.0035, 0.0095, clamp((rf.y + 0.014) / 0.022, 0.0, 1.0)), mix(0.0125, 0.0024, clamp((rf.y - 0.008) / 0.018, 0.0, 1.0)), rf.y > 0.008);' +
          '} else {' +
            'let ny = clamp((rf.y - fBotY) / max(0.001, fTopY - fBotY), 0.0, 1.0);' +
            'fW = 0.0128 * sin(ny * 2.75 + 0.30);' +
          '}' +
          'if (abs(rf.x) < fW && rf.y > fBotY && rf.y < fTopY) {' +
            'let nx = clamp(rf.x / max(0.0008, fW), -1.0, 1.0);' +
            'let cyl = 0.44 + 0.56 * sqrt(max(0.0, 1.0 - nx * nx));' +
            'var fc = select(vec3<f32>(0.96, 0.97, 0.99), vec3<f32>(0.94, 0.20, 0.15), rf.y > -0.002);' +
            'if (abs(fShape - 5.0) < 0.2) { fc = mix(vec3<f32>(0.96, 0.78, 0.14), vec3<f32>(0.92, 0.22, 0.12), smoothstep(-0.004, 0.012, rf.y)); }' +
            'else if (abs(fShape - 9.0) < 0.2) { fc = mix(vec3<f32>(0.78, 0.88, 0.98), vec3<f32>(0.18, 0.58, 0.92), smoothstep(-0.005, 0.012, rf.y)); }' +
            'else if (abs(fShape - 7.0) < 0.2) { fc = mix(vec3<f32>(0.12, 0.16, 0.22), vec3<f32>(0.88, 0.42, 0.22), step(0.45, fract(rf.y * 260.0))); }' +
            'else if (fShape > 9.5) { fc = select(vec3<f32>(0.95, 0.26, 0.18), vec3<f32>(0.96, 0.80, 0.16), rf.y > 0.0); }' +
            'else if (abs(rf.y) < 0.002) { fc = vec3<f32>(0.98, 0.80, 0.16); }' +
            'let isLedPt = (rf.y > fTopY - 0.009);' +
            'let visSub = mix(1.0, 0.48, floatSubmerge);' +
            'col = mix(col, select(fc * cyl * envTint, mix(fc * envTint, ledMain * gearK, 0.84), isLedPt && ledOn), visSub);' +
            'if (ledOn && isStick && (abs(rf.y - fTopY + 0.0145) < 0.0021 || abs(rf.y - fTopY + 0.0245) < 0.0017)) { col = mix(col, ledSub * gearK, 0.80 * visSub); }' + // 棒ウキの節
          '}' +
          // 夜光ウキ: 白熱した芯 → 色の輪 → やわらかい光の3層。沈むほど芯が消え、光が約2倍に広がって水の色と混ざる
          'if (ledOn) {' +
            'let sink = select(0.0, smoothstep(0.35, 0.95, floatSubmerge), inWater);' +
            'let ledK = min(1.35, u.u_lightB.z * 0.92) * gearK; let haloK = select(0.50, 1.0, u.u_timeMode > 0.5);' +
            'let wide = max(0.25, fSc) * (1.0 + sink); let nodes = select(1, 3, isStick);' +
            'for (var ni: i32 = 0; ni < nodes; ni = ni + 1) {' +
              'let fn1 = f32(ni); let hgt = fTopY - 0.003 - select(0.0, 0.0115 + (fn1 - 1.0) * 0.010, ni > 0);' +
              'let tipW = fUv + vec2<f32>(sn * hgt / asp, cs * hgt) * max(0.25, fSc);' + // 傾いたウキの先端に光を合わせる
              'let rG = length((uv - tipW) * vec2<f32>(asp, 1.0)) / wide;' +
              'let nodeK = select(1.0, 0.52 - (fn1 - 1.0) * 0.16, ni > 0); let hue = mix(select(ledMain, ledSub, ni > 0), vec3<f32>(0.16, 0.62, 0.66), sink * 0.45);' +
              'let core = smoothstep(0.0036, 0.0008, rG) * (1.0 - sink);' +
              'let ring = smoothstep(0.0085, 0.0030, rG) * mix(1.0, 0.42, core);' +
              'let halo = (exp(-rG * 44.0) * 0.46 + exp(-rG * 17.0) * 0.10 * select(1.0, 0.35, ni > 0)) * haloK;' +
              'col = col + (vec3<f32>(1.0, 0.98, 0.92) * core * 1.55 + hue * (ring * mix(0.95, 0.40, sink) + halo * mix(1.0, 0.85, sink))) * ledK * nodeK;' +
            '}' +
            // 水面に映る縦長の光 (さざ波で揺れる)
            'let dropY = (u.u_floatA.y - uv.y) / (0.085 * max(0.30, fSc));' +
            'if (inWater && dropY > 0.0 && dropY < 1.0) {' +
              'let wob = sin(uv.y * 180.0 + u.u_time * 6.0); let refX = ((uv.x - u.u_floatA.x) * asp + wob * 0.0024 * (0.3 + dropY) * max(0.30, fSc)) / ((0.0026 + dropY * 0.0052) * max(0.30, fSc));' +
              'let refA = exp(-refX * refX) * smoothstep(0.0, 0.07, dropY) * (1.0 - dropY) * (1.0 - dropY) * (0.62 + 0.38 * sin(uv.y * 310.0 + u.u_time * 8.3));' +
              'col = col + mix(ledMain, vec3<f32>(1.0, 0.98, 0.92), 0.16) * refA * ledK * haloK * 0.62 * (1.0 - sink * 0.75);' +
            '}' +
          '}' +
          // ウキ同心円波紋 (着水中だけ。キャスト前と飛行中は出さない)
          'let wRingR = length((uv - u.u_floatA.xy) * vec2<f32>(asp * 0.78, 2.45) / max(0.25, fSc));' +
          'if (inWater && wRingR > 0.006 && wRingR < 0.068) {' +
            'let rMask = smoothstep(0.55, 0.96, sin(wRingR * 210.0 - u.u_time * 5.4)) * smoothstep(0.068, 0.010, wRingR) * smoothstep(0.006, 0.012, wRingR);' +
            'col = mix(col, vec3<f32>(0.92, 0.97, 1.0) * envTint, rMask * (0.24 + floatSubmerge * 0.28));' +
          '}' +
        '}' +
        // ヒット魚シルエット (ファイト中 / ランディング中)
        'if (u.u_fishA.z > 0.01 && !isLakeMagma) {' +
          'let fScale = max(0.24, u.u_fishA.z); let fDirSign = select(-1.0, 1.0, u.u_fishA.w >= 0.0);' +
          'var fp = (uv - u.u_fishA.xy) * vec2<f32>(asp, 1.0) / fScale; fp.x = fp.x * fDirSign;' +
          'let swimPhase = u.u_time * mix(9.5, 22.5, clamp(u.u_fishB.z, 0.0, 1.0)) - fp.x * 58.0;' +
          'fp.y = fp.y - sin(swimPhase) * mix(0.0052, 0.0145, clamp(u.u_fishB.z, 0.0, 1.0)) * smoothstep(0.018, -0.048, fp.x);' +
          'let nxF = fp.x / 0.043;' +
          'if (abs(nxF) < 1.0) {' +
            'let halfH = 0.012 * pow(max(0.0, 1.0 - nxF * nxF), 0.56);' +
            'let fMask = smoothstep(halfH + 0.003, max(0.0, halfH - 0.001), abs(fp.y)) * clamp(u.u_fishB.x, 0.0, 0.92);' +
            'let silverFlash = pow(max(0.0, sin(swimPhase * 0.55 + fp.x * 26.0) * 0.5 + 0.5), 7.0);' +
            'col = mix(col, vec3<f32>(0.04, 0.14, 0.22) * envTint + vec3<f32>(0.78, 0.92, 1.0) * silverFlash * 0.65, fMask * 0.72);' +
          '}' +
        '}' +
        // PEライン + ドロップシャドウ
        'let p0 = u.u_rodA.xy; let p2 = u.u_rodA.zw; let p1 = u.u_rodB.xy;' +
        'if (u.u_floatA.z > 0.01) {' +
          'let l0 = p2; let l2 = u.u_floatA.xy; let lineCtrl = clamp(u._pad0.y, 0.0, 1.0);' +
          'let lineSpan = length((l2 - l0) * vec2<f32>(asp, 1.0));' +
          'let windBelly = clamp(u.u_weatherB.y * 0.0044, -0.095, 0.095) * (0.20 + lineCtrl * 0.85) * clamp(lineSpan * 1.4, 0.35, 1.15);' +
          'let sagDrop = (0.008 + lineCtrl * 0.074) * clamp(lineSpan * 1.45, 0.35, 1.20);' +
          'let l1 = vec2<f32>((l0.x + l2.x) * 0.5 + windBelly / max(0.5, asp), min(l0.y, l2.y) - sagDrop);' +
          'var lt = clamp(dot(uv - l0, l2 - l0) / max(0.0001, dot(l2 - l0, l2 - l0)), 0.0, 1.0);' +
          'for (var li: i32 = 0; li < 2; li = li + 1) {' +
            'let curL = (1.0 - lt) * (1.0 - lt) * l0 + 2.0 * (1.0 - lt) * lt * l1 + lt * lt * l2;' +
            'let dl1 = 2.0 * (1.0 - lt) * (l1 - l0) + 2.0 * lt * (l2 - l1);' +
            'lt = clamp(lt - dot(curL - uv, dl1) / max(0.0001, dot(dl1, dl1)), 0.0, 1.0);' +
          '}' +
          'let lp = (1.0 - lt) * (1.0 - lt) * l0 + 2.0 * (1.0 - lt) * lt * l1 + lt * lt * l2;' +
          'let lineDist = length((uv - lp) * vec2<f32>(asp, 1.0));' +
          'if (lineDist < 0.0019) {' +
            'col = mix(col, vec3<f32>(0.86, 0.94, 1.0) * envTint, smoothstep(0.0019, 0.0005, lineDist) * 0.86);' +
          '}' +
        '}' +
        // 釣り竿 (X45バイアス綾織りカーボン・ロッドスタイル0..5・ガイド・コロナ放電・ケミホタル・リール)
        'let chord = p2 - p0;' +
        'var rt = clamp(dot(uv - p0, chord) / max(0.0001, dot(chord, chord)), 0.0, 1.0);' +
        'for (var ri: i32 = 0; ri < 2; ri = ri + 1) {' +
          'let curP = (1.0 - rt) * (1.0 - rt) * p0 + 2.0 * (1.0 - rt) * rt * p1 + rt * rt * p2;' +
          'let d1 = 2.0 * (1.0 - rt) * (p1 - p0) + 2.0 * rt * (p2 - p1);' +
          'rt = clamp(rt - dot(curP - uv, d1) / max(0.0001, dot(d1, d1)), 0.0, 1.0);' +
        '}' +
        'let rp = (1.0 - rt) * (1.0 - rt) * p0 + 2.0 * (1.0 - rt) * rt * p1 + rt * rt * p2;' +
        'let rTan = normalize(2.0 * (1.0 - rt) * (p1 - p0) + 2.0 * rt * (p2 - p1) + vec2<f32>(1e-5));' +
        'let rNorm = vec2<f32>(-rTan.y, rTan.x);' +
        'let dRod = (uv - rp) * vec2<f32>(asp, 1.0);' +
        'let rodStyle = floor(u.u_rodB.z * 0.5);' +
        'let rodZPersp = u.u_rodB.z - 2.0 * rodStyle;' +
        'let rodThickMult = select(select(1.0, 1.18, rodStyle > 0.5 && rodStyle < 1.5), 1.38, rodStyle > 2.5 && rodStyle < 3.5);' +
        'let rodR = mix(0.017, 0.0032, pow(max(0.0, rt), 0.68)) * rodThickMult * (1.0 + rodZPersp * 0.35 * (1.0 - rt));' +
        'let distRod = length(dRod);' +
        'if (distRod < rodR + 0.016 && rt > 0.34 && fract(rt * 7.5) < 0.14) {' +
          'let gR = length(dRod - rNorm * (rodR + 0.0055));' +
          'if (abs(gR - 0.0055) < 0.0020) {' +
            'let tiFrame = select(vec3<f32>(0.82, 0.87, 0.92), vec3<f32>(0.96, 0.80, 0.20), rodStyle > 2.5 && rodStyle < 3.5);' +
            'col = mix(tiFrame, vec3<f32>(0.10, 0.12, 0.16), smoothstep(0.0044, 0.0036, gR) * 0.85) * envTint;' +
          '}' +
        '}' +
        'if (distRod < rodR) {' +
          'let side = dot(dRod, rNorm) / max(0.0005, rodR);' +
          'let cylR = 0.30 + 0.70 * sqrt(max(0.0, 1.0 - side * side));' +
          'let x45 = 0.82 + 0.18 * (sin((rt * 220.0 + side * 7.5) * 3.1415) * cos((rt * 220.0 - side * 7.5) * 3.1415));' +
          'var rc = select(vec3<f32>(0.10, 0.13, 0.18) * x45, vec3<f32>(0.06, 0.07, 0.10), rt < 0.24);' +
          'var threadC = vec3<f32>(0.86, 0.20, 0.14);' +
          'if (rodStyle > 4.5) {' +
            'let mVein = smoothstep(0.74, 0.94, ridgedFbm(vec2<f32>(rt * 28.0 - u.u_time * 0.4, side * 4.5)));' +
            'rc = select(vec3<f32>(0.06, 0.06, 0.08) + vec3<f32>(1.0, 0.34, 0.04) * mVein * 1.4, vec3<f32>(0.12, 0.10, 0.12), rt < 0.25);' +
            'threadC = vec3<f32>(1.0, 0.46, 0.08);' +
          '} else if (rodStyle > 3.5) {' +
            'rc = select(mix(vec3<f32>(0.42, 0.22, 0.08), vec3<f32>(0.62, 0.34, 0.12), x45), vec3<f32>(0.72, 0.52, 0.28), rt < 0.25);' +
            'threadC = vec3<f32>(0.14, 0.52, 0.22);' +
          '} else if (rodStyle > 2.5) {' +
            'rc = select(vec3<f32>(0.92, 0.95, 0.98) * (0.92 + 0.08 * x45), vec3<f32>(0.10, 0.12, 0.16), rt < 0.25);' +
            'threadC = vec3<f32>(0.96, 0.78, 0.16);' +
          '} else if (rodStyle > 1.5) {' +
            'rc = select(vec3<f32>(0.05, 0.26, 0.58) * x45, vec3<f32>(0.08, 0.10, 0.14), rt < 0.25);' +
            'threadC = vec3<f32>(0.20, 0.86, 0.98);' +
          '} else if (rodStyle > 0.5) {' +
            'rc = select(vec3<f32>(0.20, 0.23, 0.28) * x45, vec3<f32>(0.07, 0.08, 0.11), rt < 0.24);' +
            'threadC = vec3<f32>(0.96, 0.78, 0.18);' +
          '}' +
          'if (abs(rt - 0.17) < 0.010 || abs(rt - 0.24) < 0.010 || rt > 0.975) { rc = vec3<f32>(0.96, 0.78, 0.16); }' +
          'else if (fract(rt * 7.5) < 0.14 && rt > 0.34) { rc = threadC; }' +
          'rc = rc + vec3<f32>(0.78, 0.88, 0.98) * pow(max(0.0, 1.0 - abs(side + 0.38) * 3.4), 5.0) * select(0.75, 0.15, rt < 0.24) * 0.72;' +
          'col = rc * cylR * envTint;' +
        '}' +
        'if (u.u_weatherA.w > 0.5 && rodStyle < 3.5 && rt > 0.65 && distRod < rodR + 0.026) {' +
          'let cEnv = (0.35 + 0.65 * pow(max(0.0, sin(u.u_time * 19.0 + rt * 42.0)), 2.0)) * smoothstep(0.65, 0.96, rt);' +
          'col = col + vec3<f32>(0.42, 0.78, 1.0) * exp(-max(0.0, distRod - rodR) * 115.0) * cEnv * 0.85 * gearK;' +
        '}' +
        'let chemiPow = floor(u.u_lightB.w * 0.1) * 0.1;' +
        'if (chemiPow > 0.02) {' +
          'let rChemi = length((uv - p2) * vec2<f32>(asp, 1.0));' +
          'let cCore = smoothstep(0.0052, 0.0012, rChemi);' +
          'col = col + mix(vec3<f32>(0.22, 1.0, 0.42), vec3<f32>(0.88, 1.0, 0.82), cCore * 0.75) * min(1.5, chemiPow) * (cCore * 1.15 + exp(-rChemi * 42.0) * 0.52) * gearK;' +
        '}' +
        'let seatP = 0.6084 * p0 + 0.3432 * p1 + 0.0484 * p2;' +
        'let reelC = seatP + vec2<f32>(-0.022 / asp, 0.015);' +
        'let dReel = (uv - reelC) * vec2<f32>(asp, 1.0);' +
        'let sr = vec2<f32>(dReel.x * 0.88 - dReel.y * 0.47, dReel.x * 0.47 + dReel.y * 0.88);' +
        'if (length((sr - vec2<f32>(0.008, -0.004)) * vec2<f32>(0.85, 1.15)) < 0.016 || (abs(sr.x + 0.016) < 0.010 && abs(sr.y - 0.002) < 0.012)) {' +
          'let isSpool = (abs(sr.x + 0.016) < 0.010 && abs(sr.y - 0.002) < 0.012);' +
          'col = select(vec3<f32>(0.14, 0.17, 0.22), vec3<f32>(0.90, 0.74, 0.18), isSpool) * envTint;' +
        '}' +
      '}' +
      'return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);' +
    '}';

  /* ==========================================================================
   * 6. Stage ④ ポストプロセス (SPOT 8 方式 AgX / 水滴 / 色収差 + SPOT 7 bShock)
   * ========================================================================== */
  var POST_WGSL_SRC =
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;' +
    '@group(0) @binding(1) var u_texA: texture_2d<f32>;' +
    '@group(0) @binding(2) var u_texB: texture_2d<f32>;' +
    '@group(0) @binding(3) var u_linSamp: sampler;' +
    'struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) v_uv: vec2<f32> };' +
    '@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {' +
      'var pts = array<vec2<f32>, 6>(' +
        'vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),' +
        'vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0)' +
      ');' +
      'let p = pts[vid]; var out: VsOut;' +
      'out.pos = vec4<f32>(p, 0.0, 1.0); out.v_uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5); return out;' +
    '}' +
    'fn hash21(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123); }' +
    'fn blur9(uv: vec2<f32>, stepUv: vec2<f32>, extract: bool) -> vec3<f32> {' +
      'var w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);' +
      'let thresh = u.u_postParams.x;' +
      'var sum = vec3<f32>(0.0);' +
      'for (var i: i32 = -4; i <= 4; i = i + 1) {' +
        'var c = textureSampleLevel(u_texA, u_linSamp, clamp(uv + stepUv * f32(i), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;' +
        'if (extract) { let lm = max(c.r, max(c.g, c.b)); c = c * (max(0.0, lm - thresh) / max(lm, 1e-4)); }' +
        'sum = sum + c * w[abs(i)];' +
      '}' +
      'return sum;' +
    '}' +
    '@fragment fn fs_bloom_x(in: VsOut) -> @location(0) vec4<f32> {' +
      'return vec4<f32>(blur9(in.v_uv, vec2<f32>(2.4 / max(u.u_res.x, 1.0), 0.0), true), 1.0);' +
    '}' +
    '@fragment fn fs_bloom_y(in: VsOut) -> @location(0) vec4<f32> {' +
      'return vec4<f32>(blur9(in.v_uv, vec2<f32>(0.0, 2.4 / max(u.u_res.y, 1.0)), false), 1.0);' +
    '}' +
    '@fragment fn fs_comp(in: VsOut) -> @location(0) vec4<f32> {' +
      'let isMagma = (u.u_spotParams[0].w > 0.5);' +
      'let isOffshore = (abs(u.u_spotIdx - 3.0) < 0.2);' +
      'let slHitC = select(0.0, clamp(u.u_boatMotion.w, 0.0, 1.6), isOffshore);' +
      'let offStC = select(0.0, clamp((u.u_waveAmp - 0.28) / 1.55, 0.0, 1.0), isOffshore);' +
      'let wetGain = u.u_postParams.w;' +
      'let sprayWetLens = clamp((u.u_weatherA.y * 0.55 + max(0.0, u.u_waveAmp - 0.95) * 0.35) * wetGain + slHitC * 0.85, 0.0, 1.0);' +
      'var lensDropOff = vec2<f32>(0.0);' +
      'if (sprayWetLens > 0.08 && !isMagma) {' +
        'let dGrid = vec2<f32>(in.v_uv.x * 28.0, in.v_uv.y * 15.0);' +
        'let dCell = floor(dGrid); let dSeed = hash21(dCell + 3.7);' +
        'let dripT = fract(u.u_time * (0.28 + dSeed * 0.35) + dSeed * 7.1);' +
        'let dPos = fract(dGrid) - vec2<f32>(0.5 + (hash21(dCell + 1.3) - 0.5) * 0.55, dripT);' +
        'let dRad = (0.12 + hash21(dCell + 9.2) * 0.14) * (1.0 - dripT * 0.45);' +
        'let dropMask = smoothstep(dRad, dRad * 0.25, length(dPos * vec2<f32>(1.0, 0.65))) * step(mix(0.90, 0.46, sprayWetLens), dSeed);' +
        'lensDropOff = dPos * dropMask * 0.038 * sprayWetLens;' +
      '}' +
      'let baseUv = clamp(in.v_uv + lensDropOff, vec2<f32>(0.001), vec2<f32>(0.999));' +
      'let cVec = baseUv - vec2<f32>(0.5, 0.5);' +
      // SPOT 7 火山雷衝撃ブラー (bShock) / SPOT 3 スラム指向性衝撃ブラー
      'var bShock = 0.0;' +
      'if (isMagma) {' +
        'let bCycP = fract(u.u_time * 0.31);' +
        'bShock = smoothstep(0.88, 0.93, bCycP) * (1.0 - smoothstep(0.95, 1.0, bCycP));' +
      '}' +
      'var hdr = vec3<f32>(0.0);' +
      'if (isOffshore && (slHitC > 0.015 || offStC > 0.15)) {' +
        'let blurMag = (slHitC * 0.026 + offStC * 0.0032) * (0.35 + length(cVec) * 1.4);' +
        'let blurDir = normalize(vec2<f32>(cVec.x * 0.35, cVec.y + 0.85)) * blurMag;' +
        'let caSlam = cVec * dot(cVec, cVec) * (0.0012 + slHitC * 0.0030);' +
        'for (var bi: i32 = 0; bi < 4; bi = bi + 1) {' +
          'let bt = (f32(bi) / 3.0 - 0.5);' +
          'let bUv = clamp(baseUv + blurDir * bt, vec2<f32>(0.001), vec2<f32>(0.999));' +
          'hdr = hdr + vec3<f32>(' +
            'textureSampleLevel(u_texA, u_linSamp, clamp(bUv + caSlam, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r,' +
            'textureSampleLevel(u_texA, u_linSamp, bUv, 0.0).g,' +
            'textureSampleLevel(u_texA, u_linSamp, clamp(bUv - caSlam, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b' +
          ');' +
        '}' +
        'hdr = hdr * 0.25;' +
      '} else if (bShock > 0.005) {' +
        'let blurMag = bShock * 0.016 * (0.25 + length(cVec) * 1.4);' +
        'let caShock = cVec * dot(cVec, cVec) * (0.0014 + bShock * 0.0032);' +
        'for (var bi: i32 = 0; bi < 4; bi = bi + 1) {' +
          'let bt = (f32(bi) / 3.0 - 0.5);' +
          'let bUv = clamp(baseUv - cVec * blurMag * bt, vec2<f32>(0.001), vec2<f32>(0.999));' +
          'hdr = hdr + vec3<f32>(' +
            'textureSampleLevel(u_texA, u_linSamp, clamp(bUv + caShock, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r,' +
            'textureSampleLevel(u_texA, u_linSamp, bUv, 0.0).g,' +
            'textureSampleLevel(u_texA, u_linSamp, clamp(bUv - caShock, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b' +
          ');' +
        '}' +
        'hdr = hdr * 0.25;' +
      '} else {' +
        'let caShift = cVec * dot(cVec, cVec) * 0.0012;' +
        'hdr = vec3<f32>(' +
          'textureSampleLevel(u_texA, u_linSamp, clamp(baseUv + caShift, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r,' +
          'textureSampleLevel(u_texA, u_linSamp, baseUv, 0.0).g,' +
          'textureSampleLevel(u_texA, u_linSamp, clamp(baseUv - caShift, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b' +
        ');' +
      '}' +
      'let bloom = textureSampleLevel(u_texB, u_linSamp, in.v_uv, 0.0).rgb;' +
      'let eyeClarity = max(hdr + (hdr - bloom) * 0.14, vec3<f32>(0.0));' +
      'let fovCenter = textureSampleLevel(u_texB, u_linSamp, vec2<f32>(0.5, 0.45), 0.0).rgb;' +
      'let pupilAdapt = clamp(1.06 - dot(fovCenter, vec3<f32>(0.2126, 0.7152, 0.0722)) * 0.08, 0.90, 1.14);' +
      'let bloomGain = u.u_postParams.y;' +
      'let sp = vec2<f32>((in.v_uv.x * 2.0 - 1.0) * (u.u_res.x / max(u.u_res.y, 1.0)), 1.0 - in.v_uv.y * 2.0);' +
      'let eyeVig = clamp(1.0 - dot(sp * vec2<f32>(0.07, 0.10), sp * vec2<f32>(0.07, 0.10)), 0.90, 1.0);' +
      'let polLens = mix(vec3<f32>(1.00, 1.00, 1.00), vec3<f32>(0.95, 1.00, 1.05), select(clamp(u.u_polarized, 0.0, 1.0), 0.0, isMagma));' +
      'let expo = u.u_waterSssPost.w;' +
      'let cExp = max(eyeClarity + bloom * bloomGain, vec3<f32>(0.0)) * polLens * eyeVig * pupilAdapt * expo;' +
      'let cIn = vec3<f32>(' +
        'dot(cExp, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),' +
        'dot(cExp, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),' +
        'dot(cExp, vec3<f32>(0.04237565, 0.07843360, 0.87914297))' +
      ');' +
      'let x = clamp((log2(max(cIn, vec3<f32>(1e-6))) + 9.2) / 14.6, vec3<f32>(0.0), vec3<f32>(1.0));' +
      'let x2 = x * x; let x4 = x2 * x2;' +
      'let agxY = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;' +
      'let agxOut = clamp(vec3<f32>(' +
        'dot(agxY, vec3<f32>(1.19687900, -0.09802088, -0.09902974)),' +
        'dot(agxY, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),' +
        'dot(agxY, vec3<f32>(-0.05297163, -0.09804345, 1.15107367))' +
      '), vec3<f32>(0.0), vec3<f32>(1.0));' +
      'let richContrast = smoothstep(vec3<f32>(0.006), vec3<f32>(0.994), pow(max(vec3<f32>(0.0), agxOut), vec3<f32>(1.04)));' +
      'let luma = dot(richContrast, vec3<f32>(0.2126, 0.7152, 0.0722));' +
      'let satBoost = u.u_postParams.z + clamp(u.u_polarized, 0.0, 1.0) * 0.14;' +
      'let ditherP = floor(in.pos.xy) + vec2<f32>(fract(u.u_time * 13.7) * 71.0, fract(u.u_time * 7.3) * 37.0);' +
      'let ditherTp = (hash21(ditherP) + hash21(ditherP + vec2<f32>(17.3, 9.1)) - 1.0) * 0.00588235;' +
      'return vec4<f32>(clamp(mix(vec3<f32>(luma), richContrast, satBoost) + vec3<f32>(ditherTp), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);' +
    '}';

  /* ==========================================================================
   * 7. ブロック除去 + LRU パイプラインキャッシュ (全11SPOT共有)
   * ========================================================================== */
  function stripWgslBlock(src, tag) {
    var startTag = '/*' + tag + '_S*/';
    var endTag = '/*' + tag + '_E*/';
    var out = src;
    var sIdx = out.indexOf(startTag);
    while (sIdx >= 0) {
      var eIdx = out.indexOf(endTag, sIdx);
      if (eIdx < 0) break;
      out = out.slice(0, sIdx) + out.slice(eIdx + endTag.length);
      sIdx = out.indexOf(startTag, sIdx);
    }
    return out;
  }

  // 数値を16bit浮動小数の並びへ変換 (テトラの距離データ用)
  var halfF32 = new Float32Array(1);
  var halfU32 = new Uint32Array(halfF32.buffer);
  function toHalfFloat(v) {
    halfF32[0] = v; var x = halfU32[0]; var s = (x >>> 16) & 0x8000; var e = ((x >>> 23) & 255) - 112;
    if (e <= 0) return s; if (e >= 31) return s | 0x7bff;
    return Math.min(s | 0x7bff, (s | (e << 10) | ((x & 0x7fffff) >>> 13)) + ((x >>> 12) & 1));
  }

  function buildSpotWgsl(spotKey) {
    var sk = clampNum(Math.round(Number(spotKey) || 0), 0, 10);
    if (sk === 0) return gpu.isAndroid ? SPOT0_MAIN_WGSL_SRC.replace('LITE0: bool = false', 'LITE0: bool = true') : SPOT0_MAIN_WGSL_SRC; // Androidだけ細部の計算を近似へ
    if (sk === 3) return SPOT3_MAIN_WGSL_SRC;
    if (sk === 4) return gpu.isAndroid ? SPOT4_MAIN_WGSL_SRC.replace('LITE4: bool = false', 'LITE4: bool = true') : SPOT4_MAIN_WGSL_SRC;
    if (sk === 5) return SPOT5_MAIN_WGSL_SRC;
    if (sk === 6) return gpu.isAndroid ? SPOT6_MAIN_WGSL_SRC.replace('LITE6: bool = false', 'LITE6: bool = true') : SPOT6_MAIN_WGSL_SRC;
    if (sk === 8) return SPOT8_MAIN_WGSL_SRC;
    var out = MAIN_WGSL_SRC.replace(
      'override SPOT_IDX: f32 = 0.0;',
      'const SPOT_IDX: f32 = ' + sk.toFixed(1) + ';'
    );
    if (sk !== 0) {
      out = stripWgslBlock(out, 'W_BW_FN');
      out = stripWgslBlock(out, 'W_BW_MAIN');
      out = stripWgslBlock(out, 'W_BW_GATE');
      out = stripWgslBlock(out, 'W_BW_SHADE');
    }
    if (sk !== 1 && sk !== 2 && sk !== 4) {
      out = stripWgslBlock(out, 'W_RISO_FN');
      out = stripWgslBlock(out, 'W_RISO_MAIN');
    }
    if (sk !== 4) {
      out = stripWgslBlock(out, 'W_CAPE_FN');
      out = stripWgslBlock(out, 'W_CAPE_MAIN');
    }
    if (sk !== 3) {
      out = stripWgslBlock(out, 'W_OFF_FN');
      out = stripWgslBlock(out, 'W_OFF_MAIN');
    }
    if (sk !== 5) {
      out = stripWgslBlock(out, 'W_BROOK_FN');
      out = stripWgslBlock(out, 'W_BROOK_MAIN');
    }
    if (sk !== 6) {
      out = stripWgslBlock(out, 'W_BAY_FN');
      out = stripWgslBlock(out, 'W_BAY_MAIN');
    }
    if (sk !== 7) {
      out = stripWgslBlock(out, 'W_MAGMA_FN');
      out = stripWgslBlock(out, 'W_MAGMA_MAIN');
    }
    if (sk !== 8) {
      out = stripWgslBlock(out, 'W_ABYSS_FN');
      out = stripWgslBlock(out, 'W_ABYSS_MAIN');
    }
    if (sk !== 9) {
      out = stripWgslBlock(out, 'W_SURF_FN');
      out = stripWgslBlock(out, 'W_SURF_MAIN');
    }
    if (sk !== 10) {
      out = stripWgslBlock(out, 'W_LSURF_FN');
      out = stripWgslBlock(out, 'W_LSURF_MAIN');
    }
    return out;
  }

  /* ==========================================================================
   * 8. Three.js WebGPU 統合レイヤー (魚群AI + EZTree遅延キャッシュ + 遮蔽メッシュ)
   *    ※釣り竿・リール・ウキ・ラインは一切保持しない（WGSL第3段階へ一本化）
   * ========================================================================== */
  var threeLayer = {
    started: false,
    ready: false,
    failed: false,
    THREE: null,
    EZTree: null,
    renderer: null,
    canvas: null,
    scene: null,
    camera: null,
    sunLight: null,
    hemiLight: null,
    activeSpot: -1,
    lastW: 0,
    lastH: 0,
    fishGroup: null,
    vegGroup: null,
    fxGroup: null,
    schools: new Array(),
    allFish: new Array(),
    phaseGeos: new Array(),
    basePosArr: null,
    fishTex: null,
    fishMat: null,
    embers: null,
    gulls: null,
    isLiteMobile: false,
    spot5VegCache: null,
    spot5LastSeason: -1,
    spot5Tpl: null,
    spot5PrepStarted: false,
    spot8VegCache: null,
    spot8LastSeason: -1,

    loadDeps: async function(isMobile) {
      if (this.started) return;
      this.started = true;
      this.isLiteMobile = Boolean(isMobile);
      var dot = function(s) { return s.replace(/、/g, '.'); };
      var base = dot('https://cdn.jsdelivr.net/gh/BA7mix/nogagen_other_files@main/libs/');
      try {
        var THREE = await import(base + dot('three、webgpu、js'));
        if (!THREE || !THREE.WebGPURenderer) {
          this.failed = true;
          return;
        }
        this.THREE = THREE;
        try {
          var ezMod = await import(base + dot('ez-tree、js?v=2'));
          this.EZTree = ezMod && (ezMod.Tree || ezMod.default || ezMod);
        } catch (eEz) {
          this.EZTree = null;
        }
        var tCanvas = document.createElement('canvas');
        tCanvas.width = 16;
        tCanvas.height = 16;
        var renderer = gpu.ownVeg ? iosVeg.makeStub(THREE) : new THREE.WebGPURenderer({ canvas: tCanvas, alpha: true, antialias: !this.isLiteMobile || gpu.activeSpotKey === 5 });
        if (!gpu.ownVeg) await renderer.init();
        var layerSelf = this;
        var baseLost = renderer.onDeviceLost;
        renderer.onDeviceLost = function(info) {
          if (typeof baseLost === 'function') baseLost.call(renderer, info);
          if (layerSelf.renderer !== renderer) return;
          layerSelf.ready = false;
          layerSelf.failed = true;
          gpu.threeHasValidTex = false;
        };
        renderer.setPixelRatio(1);
        renderer.setClearColor(0x000000, 0.0);
        var scene = new THREE.Scene();
        var camera = new THREE.PerspectiveCamera(68.4, 16.0 / 9.0, 0.1, 2000.0);
        // 初回描画で投影行列が初期化され俯角が失われるのを防ぐため、座標系を先に確定
        camera.coordinateSystem = renderer.coordinateSystem;
        camera.updateProjectionMatrix();
        var sunLight = new THREE.DirectionalLight(0xfff4e0, 3.4);
        sunLight.position.set(16, 28, 22);
        var hemiLight = new THREE.HemisphereLight(0x8ecae6, 0x0a364d, 2.3);
        scene.add(sunLight);
        scene.add(hemiLight);
        if (!this.isLiteMobile) {
          var envC = document.createElement('canvas');
          envC.width = 128; envC.height = 64;
          var envG = envC.getContext('2d');
          var envGr = envG.createLinearGradient(0, 0, 0, 64);
          envGr.addColorStop(0.0, '#4a88c8');
          envGr.addColorStop(0.46, '#b8d4e8');
          envGr.addColorStop(0.52, '#2d4c1e');
          envGr.addColorStop(1.0, '#0e1c0a');
          envG.fillStyle = envGr;
          envG.fillRect(0, 0, 128, 64);
          var envTex = new THREE.CanvasTexture(envC);
          envTex.mapping = THREE.EquirectangularReflectionMapping;
          envTex.colorSpace = THREE.SRGBColorSpace;
          scene.environment = envTex;
          scene.environmentIntensity = 0.45;
        }
        scene.fog = new THREE.FogExp2(0x7ca6c4, 0.0012);

        this.canvas = tCanvas;
        this.renderer = renderer;
        this.scene = scene;
        this.camera = camera;
        this.sunLight = sunLight;
        this.hemiLight = hemiLight;
        this.fishGroup = new THREE.Group();
        this.vegGroup = new THREE.Group();
        this.fxGroup = new THREE.Group();
        scene.add(this.fishGroup);
        scene.add(this.vegGroup);
        scene.add(this.fxGroup);
        this.initSharedFishAssets();
        this.ready = true;
      } catch (e) {
        console.warn('Three.js WebGPU offline fallback (1x1 transparent):', e);
        this.failed = true;
      }
    },

    initSharedFishAssets: function() {
      var THREE = this.THREE;
      var c = document.createElement('canvas');
      c.width = 128; c.height = 64;
      var g = c.getContext('2d');
      g.clearRect(0, 0, 128, 64);
      g.filter = 'blur(3px)';
      var grad = g.createLinearGradient(0, 8, 128, 56);
      grad.addColorStop(0.0, 'rgba(20, 52, 68, 0.90)');
      grad.addColorStop(0.45, 'rgba(64, 122, 148, 0.78)');
      grad.addColorStop(0.85, 'rgba(92, 152, 174, 0.36)');
      grad.addColorStop(1.0, 'rgba(92, 152, 174, 0.0)');
      g.fillStyle = grad;
      g.beginPath();
      g.ellipse(56, 32, 48, 14, 0, 0, Math.PI * 2);
      g.fill();
      g.beginPath();
      g.moveTo(96, 32); g.lineTo(122, 18); g.lineTo(116, 32); g.lineTo(122, 46);
      g.closePath(); g.fill();
      this.fishTex = new THREE.CanvasTexture(c);
      this.fishTex.colorSpace = THREE.SRGBColorSpace;
      this.fishMat = new THREE.MeshLambertMaterial({
        map: this.fishTex,
        color: 0xffffff,
        emissive: 0x062838,
        emissiveIntensity: 0.55,
        transparent: true,
        opacity: 0.30,
        depthWrite: false
      });

      var rings = 12; var segs = 8;
      var pos = new Array(); var uvs = new Array(); var idx = new Array();
      var i = 0; var j = 0;
      for (i = 0; i <= rings; i++) {
        var t = i / rings;
        var z = 0.5 - t;
        var rx = 0.0; var ry = 0.0;
        if (t < 0.80) {
          var u = t / 0.80;
          var env = Math.sin(Math.pow(u, 0.68) * Math.PI);
          rx = 0.072 * env;
          ry = 0.135 * env;
        } else {
          var tailU = (t - 0.80) / 0.20;
          rx = 0.012 * (1.0 - tailU * 0.7);
          ry = 0.032 + tailU * 0.135;
        }
        for (j = 0; j <= segs; j++) {
          var a = (j / segs) * Math.PI * 2.0;
          pos.push(Math.sin(a) * rx, Math.cos(a) * ry, z);
          uvs.push(t, 0.5 - Math.cos(a) * 0.48);
        }
      }
      var stride = segs + 1;
      for (i = 0; i < rings; i++) {
        for (j = 0; j < segs; j++) {
          var ia = i * stride + j; var ib = ia + 1; var ic = (i + 1) * stride + j; var id = ic + 1;
          idx.push(ia, ic, ib, ib, ic, id);
        }
      }
      var baseGeo = new THREE.BufferGeometry();
      baseGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      baseGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      baseGeo.setIndex(idx);
      baseGeo.computeVertexNormals();
      this.basePosArr = new Float32Array(baseGeo.attributes.position.array);
      this.phaseGeos = new Array();
      for (i = 0; i < 4; i++) {
        this.phaseGeos.push(baseGeo.clone());
      }
    },

    rebuildForSpot: function(spotIdx) {
      var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
      if (!this.ready || this.activeSpot === sk) return;
      if ((this.activeSpot === 8 || this.activeSpot === 4) && !gpu.ownVeg) iosReal.lightOff(this);
      this.activeSpot = sk;
      var THREE = this.THREE;
      var preset = getPreset(sk);

      while (this.fishGroup.children.length > 0) this.fishGroup.remove(this.fishGroup.children.at(0));
      while (this.vegGroup.children.length > 0) this.vegGroup.remove(this.vegGroup.children.at(0));
      while (this.fxGroup.children.length > 0) this.fxGroup.remove(this.fxGroup.children.at(0));
      this.schools = new Array();
      this.allFish = new Array();
      this.embers = null;
      this.gulls = null;

      // 特別保護: SPOT 7 の HemisphereLight groundColor はマグマオレンジ 0xff4500 を強制
      this.hemiLight.color.setHex(preset.hemiSky);
      this.hemiLight.groundColor.setHex(preset.isMagma ? 0xff4500 : preset.hemiGround);
      this.hemiLight.intensity = preset.hemiInt;
      this.sunLight.color.setHex(preset.sunHex);
      this.sunLight.intensity = preset.sunInt;
      this.fishMat.emissive.setHex(preset.isMagma ? 0x661800 : 0x062838);
      this.fishMat.emissiveIntensity = preset.isMagma ? 1.35 : 0.55;

      // 魚群構築 (全11SPOT × 4種プリセット = 44種対応)
      var numSchools = (sk === 5) ? 4 : (sk === 4 ? 0 : 3); // SPOT 4 の魚は背景と一緒に描く (pierFish)
      var s = 0;
      for (s = 0; s < numSchools; s++) {
        var sp = preset.species.at(s % preset.species.length);
        var cnt = sp.countMin + Math.floor(((s * 7 + sk * 3) % 5) * 0.2 * (sp.countMax - sp.countMin));
        var cx = (s - 1) * 5.2;
        var cz = preset.isOffshore ? (12.0 + s * 6.0) : (sk === 9 || sk === 10 ? (17.5 + s * 4.5) : (8.8 + s * 3.8));
        var depth = sp.depthMin + 0.5 * (sp.depthMax - sp.depthMin);
        var dirSign = (s % 2 === 0) ? 1.0 : -1.0;
        var school = {
          sp: sp, centerX: cx, centerZ: cz, baseDepth: depth,
          vx: dirSign * sp.speed, vz: 0.0, phaseOff: s * 1.7
        };
        this.schools.push(school);
        var mat = this.fishMat.clone();
        mat.color.setHex(sp.tint);
        var inst = new THREE.InstancedMesh(this.phaseGeos.at(s % 4), mat, cnt);
        inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        var members = new Array();
        var k = 0;
        for (k = 0; k < cnt; k++) {
          var ang = (k / cnt) * Math.PI * 2.0 + s * 1.1;
          var rad = Math.sqrt((k + 0.5) / cnt) * (1.2 + Math.sqrt(cnt) * 0.16);
          members.push({
            ox: Math.cos(ang) * rad * 1.6,
            oz: Math.sin(ang) * rad * 0.9,
            oy: ((k % 5) - 2) * 0.08,
            sc: 0.85 + (k % 7) * 0.05
          });
        }
        if (sk === 5) inst.frustumCulled = false;
        school.inst = inst;
        school.members = members;
        this.fishGroup.add(inst);
      }

      // SPOT 5: EZTree / プロシージャル InstancedMesh 植生一括構築＆キャッシュ
      if (sk === 5) {
        this.buildOrAttachSpot5Vegetation();
        this.spot5LastSeason = -1;
      }

      // SPOT 8: 渓谷森林(512x512テクスチャ・InstancedMesh) + 岩飛沫450粒子 + 巨岩透明遮蔽メッシュ
      if (sk === 8) {
        this.buildOrAttachSpot8Vegetation();
        this.spot8LastSeason = -1;
      }

      // SPOT 7: 下から赤く照らされる火山火の粉パーティクル
      if (preset.hasEmbers) {
        var eCnt = 90;
        var ePos = new Float32Array(eCnt * 3);
        var eSeeds = new Float32Array(eCnt);
        var ei = 0;
        for (ei = 0; ei < eCnt; ei++) {
          ePos[ei * 3 + 0] = (Math.random() - 0.5) * 28.0;
          ePos[ei * 3 + 1] = Math.random() * 14.0;
          ePos[ei * 3 + 2] = 2.0 + Math.random() * 28.0;
          eSeeds[ei] = Math.random() * 100.0;
        }
        var eGeo = new THREE.BufferGeometry();
        eGeo.setAttribute('position', new THREE.BufferAttribute(ePos, 3));
        var eMat = new THREE.PointsMaterial({ color: 0xff6a1a, size: 0.22, transparent: true, opacity: 0.92, depthWrite: false });
        var ePts = new THREE.Points(eGeo, eMat);
        this.embers = { pts: ePts, geo: eGeo, seeds: eSeeds, count: eCnt };
        this.fxGroup.add(ePts);
      }

      // SPOT 9: 遠景カモメ (ウミネコ) 編隊
      if (preset.hasGulls) {
        var gGrp = new THREE.Group();
        var gGeo = new THREE.BufferGeometry();
        var gVerts = new Float32Array(new Array(
          0.0, 0.0, 0.14,  -0.55, 0.08, -0.05,  0.0, 0.0, -0.14,
          0.0, 0.0, 0.14,   0.0, 0.0, -0.14,    0.55, 0.08, -0.05
        ));
        gGeo.setAttribute('position', new THREE.BufferAttribute(gVerts, 3));
        gGeo.computeVertexNormals();
        var gMat = new THREE.MeshBasicMaterial({ color: 0xf4f7fb, side: THREE.DoubleSide });
        var gullItems = new Array();
        var gi = 0;
        for (gi = 0; gi < 7; gi++) {
          var gm = new THREE.Mesh(gGeo, gMat);
          gGrp.add(gm);
          gullItems.push({ mesh: gm, phase: gi * 0.9, r: 14.0 + gi * 3.2, h: 6.5 + (gi % 3) * 2.4 });
        }
        this.gulls = gullItems;
        this.fxGroup.add(gGrp);
      }
    },

    updateAndRender: function(env, w, h) {
      if (!this.ready || !this.renderer) return false;
      var sk = env.spotIdx;
      if (sk === 5 && !this.spot5VegCache && !this.spot5Tpl) {
        this.prepareSpot5Templates();
        return false;
      }
      if (this.activeSpot !== sk) this.rebuildForSpot(sk);
      var tick5 = (sk !== 5) || env.threeTick !== false;

      if (this.lastW !== w || this.lastH !== h) {
        this.lastW = w;
        this.lastH = h;
        this.renderer.setSize(w, h, false);
      }
      var aspect = w / Math.max(1, h);
      var fovScale = env.fovScale;
      var basePitch = env.basePitch;
      var cam = this.camera;
      // 樽型歪み0.0・線形ピンホール投影行列をWGSLと1px一致させる
      cam.projectionMatrix.elements[0] = 1.0 / (fovScale * aspect);
      cam.projectionMatrix.elements[5] = 1.0 / fovScale;
      cam.projectionMatrix.elements[8] = 0.0;
      cam.projectionMatrix.elements[9] = basePitch / fovScale;
      cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
      cam.position.set(env.camX, env.camY, -env.camZ);
      cam.rotation.order = 'YXZ';
      cam.rotation.y = -env.camPanYaw;
      cam.rotation.x = 0.0;

      // 太陽ライトを JS 事前ベイク値へ 100% 同期
      this.sunLight.position.set(env.sunDir.at(0) * 40.0, env.sunDir.at(1) * 40.0, -env.sunDir.at(2) * 40.0);
      if (env.preset.isMagma) {
        this.hemiLight.groundColor.setHex(0xff4500);
        this.hemiLight.intensity = 2.8;
      }

      // SPOT 5 季節連動・環境フォグ・風揺れ/水生植物/生物アニメ更新
      if (sk === 5 && this.spot5VegCache) {
        this.updateSpot5Environment(env);
        var wetK5 = env.thunder > 0.45 ? 0.56 : (env.rain > 0.35 ? 0.68 : 1.0);
        var lDim5 = (env.timeMode > 2.5 ? 0.22 : (env.timeMode > 1.5 ? 0.78 : (env.timeMode > 0.5 ? 0.85 : 1.0))) * wetK5;
        var key5 = Math.round(env.season) + '_' + lDim5.toFixed(3);
        if (this.spot5LastSeason !== key5) {
          this.applySpot5Season(env.season, lDim5);
          iosVeg.seasonAquatic(this, Math.round(env.season), lDim5);
          this.spot5LastSeason = key5;
        }
        if (tick5) this.updateSpot5Dynamic(env);
        if (tick5) iosVeg.updateAquatic(this, env);
      } else if (this.scene && this.scene.fog) {
        this.scene.fog.density = 0.0;
        this.scene.environmentIntensity = 0.45;
      }

      // SPOT 8 季節連動 & 岩飛沫450粒子アニメ
      if (sk === 8 && this.spot8VegCache) {
        if (this.spot8LastSeason !== env.season) {
          this.applySpot8Season(env.season);
          this.spot8LastSeason = env.season;
        }
        this.updateSpot8Spray(env.timeSec, env.waveAmp, env.timeMode, env.windX);
      }
      iosReal.step(this, env);

      // 魚群アニメ更新 + 地形遮蔽 (オクルージョン) 反映
      var THREE = this.THREE;
      var dummy = new THREE.Object3D();
      var t = env.timeSec;
      var polBoost = env.polarized > 0.5 ? 0.50 : 0.28;
      var si = 0;
      if (sk === 5 && tick5) this.updateSpot5Fish(env);
      for (si = 0; si < this.schools.length; si++) {
        if (sk === 5) break;
        var sc = this.schools.at(si);
        var cx = (sk === 5 ? (env.camX * 0.55 + sc.centerX * 1.25) : sc.centerX) + Math.sin(t * 0.22 * sc.sp.speed + sc.phaseOff) * (sk === 5 ? 7.8 : 5.8);
        var cz = (sk === 5 ? (11.5 + si * 4.6) : sc.centerZ) + Math.cos(t * 0.14 + sc.phaseOff) * (sk === 5 ? 3.2 : 1.8);
        var heading = Math.atan2(Math.cos(t * 0.22 * sc.sp.speed + sc.phaseOff) * 5.8, -Math.sin(t * 0.14 + sc.phaseOff) * 1.8);
        sc.inst.material.opacity = env.preset.isMagma ? 0.55 : clampNum(polBoost * (env.timeMode > 2.5 ? 0.45 : 1.0), 0.10, 0.65);
        var mi = 0;
        for (mi = 0; mi < sc.members.length; mi++) {
          var mb = sc.members.at(mi);
          var wx = cx + mb.ox;
          var wz = cz + mb.oz;
          // 陸地・防波堤・桟橋の内部にいる個体は非表示 (オクルージョン一致)
          var onLand = window.checkNogaminWebGPULandHit(sk, wx, wz);
          var wy = env.preset.waterLevelY - sc.baseDepth + mb.oy;
          dummy.position.set(wx, wy, -wz);
          dummy.rotation.set(0.0, heading, 0.0);
          var sMul = onLand ? 0.0 : (sc.sp.len * 3.2 * mb.sc);
          dummy.scale.set(sMul * sc.sp.thick, sMul, sMul);
          dummy.updateMatrix();
          sc.inst.setMatrixAt(mi, dummy.matrix);
        }
        sc.inst.instanceMatrix.needsUpdate = true;
      }

      // SPOT 7 火の粉
      if (this.embers) {
        var ep = this.embers.geo.attributes.position.array;
        var es = this.embers.seeds;
        var ei = 0;
        for (ei = 0; ei < this.embers.count; ei++) {
          var yVal = (es[ei] + t * 2.2) % 14.0;
          ep[ei * 3 + 0] += Math.sin(t * 1.6 + es[ei]) * 0.015;
          ep[ei * 3 + 1] = yVal;
        }
        this.embers.geo.attributes.position.needsUpdate = true;
      }

      // SPOT 9 カモメ
      if (this.gulls) {
        var gi = 0;
        for (gi = 0; gi < this.gulls.length; gi++) {
          var gObj = this.gulls.at(gi);
          var ga = t * 0.28 + gObj.phase;
          gObj.mesh.position.set(Math.sin(ga) * gObj.r, gObj.h + Math.sin(t * 2.4 + gObj.phase) * 0.45, -(24.0 + Math.cos(ga) * 8.0));
          gObj.mesh.rotation.set(0.0, -ga, Math.sin(t * 6.5 + gObj.phase) * 0.35);
        }
      }

      this.renderer.render(this.scene, this.camera);
      return true;
    },

    createSpot5LeafPbrSet: function(isConifer) {
      var THREE = this.THREE;
      var lite = this.isLiteMobile;
      var S = lite ? 256 : 512;
      var sc = S / 512;
      var c = document.createElement('canvas');
      c.width = S; c.height = S;
      var g = c.getContext('2d');
      g.clearRect(0, 0, S, S);
      g.save();
      g.scale(sc, sc);
      var rndT = function(a, b) {
        var v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
        return v - Math.floor(v);
      };
      var twigs = new Array();
      var growTwig = function(x0, y0, ang, len, wid, depth) {
        var steps = 7;
        var px = x0; var py = y0;
        var bend = (rndT(depth * 17, ang * 5.0) - 0.5) * 0.08;
        var s = 1;
        for (s = 1; s <= steps; s++) {
          var u = s / steps;
          var curA = ang + bend * u;
          var nx = px + Math.cos(curA) * (len / steps);
          var ny = py + Math.sin(curA) * (len / steps);
          g.strokeStyle = depth < 2 ? '#29170b' : '#3a2515';
          g.lineWidth = Math.max(0.8, wid * (1.0 - u * 0.48));
          g.lineCap = 'round';
          g.beginPath(); g.moveTo(px, py); g.lineTo(nx, ny); g.stroke();
          if (depth >= 1 && s >= 2) twigs.push({ x: nx, y: ny, a: curA, d: depth });
          if (depth < 4 && s >= 2 && s % 2 === 1) {
            var side = ((s + depth) % 2 === 0 ? 1 : -1);
            growTwig(nx, ny, curA + side * (0.46 + rndT(s, depth) * 0.22), len * (0.62 - depth * 0.06), wid * 0.56, depth + 1);
          }
          px = nx; py = ny;
        }
      };
      growTwig(256, 495, -Math.PI * 0.5 + 0.03, 380, 4.8, 0);
      growTwig(256, 435, -Math.PI * 0.5 - 0.56, 248, 3.0, 1);
      growTwig(256, 420, -Math.PI * 0.5 + 0.58, 242, 3.0, 1);
      var ti = 0; var k = 0;
      if (isConifer) {
        for (ti = 0; ti < twigs.length; ti++) {
          var twC = twigs.at(ti);
          for (k = 0; k < 20; k++) {
            var r1c = rndT(ti * 19 + k, 1.7); var r2c = rndT(ti * 23 + k, 5.3);
            var sideC = (k % 2 === 0 ? 1 : -1);
            var na = twC.a + sideC * (0.16 + r1c * 1.18) + (r2c - 0.5) * 0.24;
            var ox = twC.x + (rndT(k, ti) - 0.5) * 5.5;
            var oy = twC.y + (rndT(ti, k) - 0.5) * 5.5;
            var nLen = 11 + r2c * 8;
            var shC = 122 + Math.floor(r1c * 96 + (twC.d * 12));
            g.save(); g.translate(ox, oy); g.rotate(na + Math.PI * 0.5);
            g.fillStyle = 'rgb(' + Math.floor(shC * 0.85) + ',' + shC + ',' + Math.floor(shC * 0.88) + ')';
            g.beginPath(); g.moveTo(0, 0); g.lineTo(0.75, -nLen * 0.86); g.lineTo(0, -nLen); g.lineTo(-0.75, -nLen * 0.86); g.closePath(); g.fill();
            g.restore();
          }
        }
      } else {
        for (ti = 0; ti < twigs.length; ti++) {
          var twB = twigs.at(ti);
          var leafN = twB.d >= 3 ? 5 : (twB.d >= 2 ? 3 : 2);
          for (k = 0; k < leafN; k++) {
            var r1 = rndT(ti * 17 + k, 2.9); var r2 = rndT(ti * 31 + k, 7.1); var r3 = rndT(ti * 43 + k, 9.7);
            if (r3 < 0.22) continue;
            var sideB = (k % 2 === 0 ? 1 : -1);
            var rot = twB.a + sideB * (0.42 + r1 * 0.98) + (r2 - 0.5) * 0.55 + Math.PI * 0.5;
            var dist = 3 + r2 * 10;
            var cx = twB.x + Math.cos(rot - Math.PI * 0.5) * dist;
            var cy = twB.y + Math.sin(rot - Math.PI * 0.5) * dist;
            if (cx < 18 || cx > 494 || cy < 18 || cy > 490) continue;
            var lw = 3.8 + r1 * 2.8; var lh = 8 + r2 * 5.5;
            var sh = 126 + Math.floor(r3 * 98 + (twB.d * 10));
            g.save(); g.translate(cx, cy); g.rotate(rot);
            var lg = g.createLinearGradient(0, -lh, 0, lh);
            lg.addColorStop(0.0, 'rgb(' + Math.min(255, sh + 24) + ',' + Math.min(255, sh + 28) + ',' + Math.min(255, sh + 16) + ')');
            lg.addColorStop(1.0, 'rgb(' + Math.max(40, sh - 28) + ',' + Math.max(45, sh - 24) + ',' + Math.max(35, sh - 28) + ')');
            g.fillStyle = lg;
            g.beginPath(); g.moveTo(0, -lh);
            var sIdx = 1;
            for (sIdx = 1; sIdx <= 5; sIdx++) {
              var uL = sIdx / 6; var wE = Math.sin(uL * Math.PI) * lw; var yP = -lh + uL * lh * 2.0;
              g.lineTo(wE * 1.12, yP - 1.3); g.lineTo(wE * 0.82, yP + 1.0);
            }
            g.lineTo(0, lh);
            for (sIdx = 5; sIdx >= 1; sIdx--) {
              var uR = sIdx / 6; var wER = Math.sin(uR * Math.PI) * lw; var yPR = -lh + uR * lh * 2.0;
              g.lineTo(-wER * 0.82, yPR + 1.0); g.lineTo(-wER * 1.12, yPR - 1.3);
            }
            g.closePath(); g.fill();
            g.strokeStyle = 'rgba(18, 30, 10, 0.38)'; g.lineWidth = 0.6; g.stroke();
            g.strokeStyle = 'rgba(255, 255, 255, 0.46)'; g.lineWidth = 0.9;
            g.beginPath(); g.moveTo(0, -lh * 0.88); g.lineTo(0, lh * 0.88); g.stroke();
            var vI = -3;
            for (vI = -3; vI <= 3; vI += 2) {
              var vy = vI * lh * 0.21; var vw = Math.cos(vI * 0.32) * lw * 0.72;
              g.lineWidth = 0.55; g.beginPath(); g.moveTo(0, vy); g.lineTo(vw, vy + 2.2); g.moveTo(0, vy); g.lineTo(-vw, vy + 2.2); g.stroke();
            }
            g.restore();
          }
        }
      }
      g.restore();
      var tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
      if (lite) return { map: tex, normalMap: null };
      var nCanvas = document.createElement('canvas');
      nCanvas.width = 256; nCanvas.height = 256;
      var ng = nCanvas.getContext('2d');
      ng.fillStyle = 'rgb(128,128,255)'; ng.fillRect(0, 0, 256, 256);
      ng.drawImage(c, 0, 0, 256, 256);
      var imgD = ng.getImageData(0, 0, 256, 256); var d = imgD.data;
      var pIdx = 0;
      for (pIdx = 0; pIdx < d.length; pIdx += 4) {
        var lum = (d[pIdx] * 0.3 + d[pIdx + 1] * 0.59 + d[pIdx + 2] * 0.11) / 255.0;
        d[pIdx] = Math.floor(128 + (lum - 0.5) * 110);
        d[pIdx + 1] = Math.floor(128 + (lum - 0.5) * 110);
        d[pIdx + 2] = 242; d[pIdx + 3] = 255;
      }
      ng.putImageData(imgD, 0, 0);
      var normTex = new THREE.CanvasTexture(nCanvas);
      return { map: tex, normalMap: normTex };
    },

    buildSpot5EZTemplate: function(presetName, seed, isConifer, droopForce) {
      var THREE = this.THREE;
      if (!this.EZTree) return null;
      try {
        var t = new this.EZTree();
        t.loadPreset(presetName);
        t.options.seed = seed;
        if (t.options.branch && t.options.branch.gnarliness) {
          var gk;
          for (gk in t.options.branch.gnarliness) t.options.branch.gnarliness[gk] *= 0.15;
        }
        if (droopForce !== undefined && t.options.branch && t.options.branch.force) {
          t.options.branch.force.direction.x = 0;
          t.options.branch.force.direction.y = -1;
          t.options.branch.force.direction.z = 0;
          t.options.branch.force.strength = Math.abs(droopForce) * 0.35;
        }
        if (t.options.leaves) {
          var baseLeafCnt = isConifer ? 110 : 135;
          var nearK5 = (presetName === 'Ash Medium' || presetName === 'Oak Small') ? ((this.isLiteMobile && !gpu.isApple) ? 0.16 : 0.34) : (this.isLiteMobile ? 0.55 : 1.0);
          t.options.leaves.count = Math.max(12, Math.round(baseLeafCnt * nearK5));
          t.options.leaves.size = (t.options.leaves.size || 2.0) * 1.45 * Math.min(1.55, Math.pow(nearK5, -0.36));
        }
        t.generate();
        var bGeo = t.branchesMesh.geometry.clone();
        var lGeo = t.leavesMesh.geometry.clone();
        bGeo.computeBoundingBox();
        var bBox = bGeo.boundingBox;
        var bHeight = Math.max(0.1, bBox.max.y - bBox.min.y);
        var bPos = bGeo.attributes.position;
        var bi = 0;
        for (bi = 0; bi < bPos.count; bi++) {
          var py = bPos.getY(bi) - bBox.min.y;
          var flare = 1.0 + Math.pow(Math.max(0.0, 1.0 - py / (bHeight * 0.22)), 2.2) * 0.75;
          bPos.setXYZ(bi, bPos.getX(bi) * flare, py, bPos.getZ(bi) * flare);
        }
        bPos.needsUpdate = true;
        bGeo.computeVertexNormals();
        var xzScale = 1.0 / Math.max(0.1, Math.max(bBox.max.x - bBox.min.x, bBox.max.z - bBox.min.z));
        bGeo.scale(xzScale * 0.32, 1.0 / bHeight, xzScale * 0.32);
        lGeo.computeBoundingBox();
        var lBox = lGeo.boundingBox;
        var lCenter = lBox.getCenter(new THREE.Vector3());
        var lRadius = Math.max(0.5, lBox.getSize(new THREE.Vector3()).length() * 0.5);
        var posAttr = lGeo.attributes.position;
        var nrmAttr = lGeo.attributes.normal;
        var colArr = new Float32Array(posAttr.count * 3);
        var li = 0;
        for (li = 0; li < posAttr.count; li++) {
          var vx = posAttr.getX(li) - lCenter.x;
          var vy = posAttr.getY(li) - lCenter.y;
          var vz = posAttr.getZ(li) - lCenter.z;
          var dist = Math.max(0.001, Math.hypot(vx, vy, vz));
          var sx = vx / dist; var sy = vy / dist; var sz = vz / dist;
          nrmAttr.setXYZ(li, nrmAttr.getX(li) * 0.30 + sx * 0.70, nrmAttr.getY(li) * 0.30 + sy * 0.70, nrmAttr.getZ(li) * 0.30 + sz * 0.70);
          var radialAo = Math.min(1.0, 0.08 + Math.pow(dist / lRadius, 1.35) * 0.82 + Math.max(0.0, sy) * 0.28);
          colArr[li * 3] = radialAo;
          colArr[li * 3 + 1] = radialAo;
          colArr[li * 3 + 2] = radialAo;
        }
        nrmAttr.needsUpdate = true;
        lGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
        lGeo.translate(-lCenter.x, -lCenter.y, -lCenter.z);
        var lSize = lBox.getSize(new THREE.Vector3());
        lGeo.scale(1.0 / Math.max(0.1, lSize.x), 1.0 / Math.max(0.1, lSize.y), 1.0 / Math.max(0.1, lSize.z));
        return { branchGeo: bGeo, leafGeo: lGeo, branchMat: t.branchesMesh.material };
      } catch (e) {
        return null;
      }
    },

    // EZTree生成を1本ずつ分割実行し、入場時のメインスレッド停止を防ぐ
    prepareSpot5Templates: async function() {
      if (this.spot5PrepStarted) return;
      this.spot5PrepStarted = true;
      var gapMs = gpu.isApple ? 80 : 0;
      var rest = function(ms) { return new Promise(function(res) { setTimeout(res, ms + gapMs); }); };
      try {
        var tpl = {};
        tpl.broadPbr = this.createSpot5LeafPbrSet(false); await rest(0);
        tpl.conifPbr = this.createSpot5LeafPbrSet(true); await rest(0);
        tpl.broad = this.buildSpot5EZTemplate('Ash Large', 4021, false, 0.008); await rest(0);
        tpl.conif = this.buildSpot5EZTemplate('Pine Large', 8812, true, 0.020); await rest(0);
        tpl.pinePad = this.buildSpot5EZTemplate('Pine Small', 1934, true, 0.025); await rest(0);
        tpl.willow = this.buildSpot5EZTemplate('Ash Medium', 6109, false, 0.052); await rest(0);
        tpl.bush = this.buildSpot5EZTemplate('Oak Small', 3317, false, 0.032);
        // 樹皮画像の読込完了を待ってから画像化する (最大3秒)
        var bark = tpl.broad && tpl.broad.branchMat ? tpl.broad.branchMat.map : null;
        var tries = 0;
        while (bark && !(bark.image && bark.image.width > 0 && bark.image.complete !== false) && tries < 60) {
          await rest(50);
          tries++;
        }
        this.spot5Tpl = tpl;
      } catch (e) {
        console.warn('SPOT 5 vegetation prepare failed:', e);
        this.failed = true;
      }
    },

    // 遠景樹木を種類×4方向のアトラスへ1回だけ描画し、板ポリゴン(インポスター)化する
    bakeSpot5Atlas: function(types) {
      var THREE = this.THREE;
      if (gpu.ownVeg) return iosVeg.bakeAtlas(THREE, types, gpu.isApple ? 256 : 128, 4);
      var px = this.isLiteMobile ? 128 : 256;
      var views = 4;
      // WebGPU仕様: MSAA(samples)とミップマップは併用不可。samplesは指定しないこと
      var rt = new THREE.RenderTarget(px * types.length, px * views, {
        generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter
      });
      rt.texture.colorSpace = THREE.SRGBColorSpace;
      var bScene = new THREE.Scene();
      var bCam = new THREE.OrthographicCamera(0, types.length, views, 0, 0.1, 20.0);
      bCam.position.set(0, 0, 10);
      var plateGeo = new THREE.PlaneGeometry(1, 1);
      var ti = 0; var vi = 0; var pi = 0;
      for (ti = 0; ti < types.length; ti++) {
        var ty = types.at(ti);
        ty.geo.computeBoundingBox();
        var bb = ty.geo.boundingBox; var pa = ty.geo.attributes.position;
        var rad = 0.01;
        for (pi = 0; pi < pa.count; pi++) rad = Math.max(rad, Math.hypot(pa.getX(pi), pa.getZ(pi)));
        ty.w = rad * 2.0 / 0.96;
        ty.h = Math.max(0.01, bb.max.y - bb.min.y) / 0.96;
        ty.midY = (bb.max.y + bb.min.y) * 0.5;
        var bMat = new THREE.MeshBasicMaterial({ map: ty.map || null, color: ty.map ? 0xffffff : ty.edge, alphaTest: ty.alphaTest || 0.0, vertexColors: Boolean(ty.geo.attributes.color), side: THREE.DoubleSide, fog: false });
        // 透明部にも葉色を敷き、縮小時の黒フチを防ぐ (アルファ0)
        var pMat = new THREE.MeshBasicMaterial({ color: ty.edge, transparent: true, opacity: 0.0, blending: THREE.NoBlending, depthWrite: false, fog: false });
        for (vi = 0; vi < views; vi++) {
          var bm = new THREE.Mesh(ty.geo, bMat);
          bm.scale.set(1.0 / ty.w, 1.0 / ty.h, 1.0 / ty.w);
          bm.rotation.y = 0.35 + vi * 1.5708;
          bm.position.set(ti + 0.5, vi + 0.5 - ty.midY / ty.h, 0);
          var pm = new THREE.Mesh(plateGeo, pMat);
          pm.position.set(ti + 0.5, vi + 0.5, -4);
          bScene.add(bm, pm);
        }
      }
      this.renderer.setRenderTarget(rt);
      this.renderer.render(bScene, bCam);
      this.renderer.setRenderTarget(null);
      return { rt: rt, types: types, views: views };
    },

    // items: { x, y, z, sx, sy, seed } を4方向ぶんのInstancedMeshへ振り分ける
    makeSpot5Cards: function(root, atlas, typeIdx, items, mat, push) {
      var THREE = this.THREE;
      var ty = atlas.types.at(typeIdx);
      var meshes = new Array(); var slots = new Array(); var counts = new Array(0, 0, 0, 0);
      var i = 0; var v = 0;
      for (i = 0; i < items.length; i++) {
        var sd = Math.abs(items.at(i).seed) * 57.31;
        var vw = Math.floor((sd - Math.floor(sd)) * atlas.views) % atlas.views;
        slots.push({ v: vw, j: counts.at(vw) });
        counts[vw] = counts.at(vw) + 1;
      }
      for (v = 0; v < atlas.views; v++) {
        var g = new THREE.PlaneGeometry(1, 1, 3, 3);
        var p = g.attributes.position; var n = g.attributes.normal; var uv = g.attributes.uv;
        var shade = new Float32Array(p.count * 3);
        for (i = 0; i < p.count; i++) {
          var nx = p.getX(i) * 1.7; var ny = p.getY(i) * 1.5 + 0.25;
          var nl = Math.hypot(nx, ny, 0.75);
          n.setXYZ(i, nx / nl, ny / nl, 0.75 / nl);
          // RenderTargetは上端がv=0のため上下を反転して参照する
          uv.setXY(i, (typeIdx + uv.getX(i)) / atlas.types.length, 1.0 - (v + uv.getY(i)) / atlas.views);
          var sh = ty.selfShade ? (0.66 + 0.42 * (p.getY(i) + 0.5)) : 1.0;
          shade[i * 3] = sh; shade[i * 3 + 1] = sh; shade[i * 3 + 2] = sh;
        }
        g.setAttribute('color', new THREE.BufferAttribute(shade, 3));
        var m = new THREE.InstancedMesh(g, mat, Math.max(1, counts.at(v)));
        m.count = counts.at(v);
        m.frustumCulled = false;
        root.add(m);
        meshes.push(m);
      }
      var dummy = new THREE.Object3D();
      var cards = {
        items: items,
        place: function(idx, dx) {
          var it = items.at(idx); var sl = slots.at(idx);
          var toX = -it.x; var toZ = it.z - 4.8;
          var len = Math.max(0.01, Math.hypot(toX, toZ));
          dummy.position.set(it.x + dx + toX / len * push, it.y + ty.midY * it.sy, -it.z + toZ / len * push);
          dummy.rotation.set(0, Math.atan2(toX, toZ), 0);
          dummy.scale.set(ty.w * it.sx, ty.h * it.sy, 1);
          dummy.updateMatrix();
          meshes.at(sl.v).setMatrixAt(sl.j, dummy.matrix);
        },
        setColor: function(idx, col) { var sl = slots.at(idx); meshes.at(sl.v).setColorAt(sl.j, col); },
        flush: function() {
          var k = 0;
          for (k = 0; k < meshes.length; k++) {
            meshes.at(k).instanceMatrix.needsUpdate = true;
            if (meshes.at(k).instanceColor) meshes.at(k).instanceColor.needsUpdate = true;
          }
        },
        setVisible: function(on) { var k = 0; for (k = 0; k < meshes.length; k++) meshes.at(k).visible = on; }
      };
      var white = new THREE.Color(0xffffff);
      for (i = 0; i < items.length; i++) { cards.place(i, 0.0); cards.setColor(i, white); }
      cards.flush();
      return cards;
    },

    buildOrAttachSpot5Vegetation: function() {
      var THREE = this.THREE;
      if (this.spot5VegCache) {
        this.vegGroup.add(this.spot5VegCache.root);
        return;
      }
      var root = new THREE.Group();
      var fHash = function(x, y) { var s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123; return s - Math.floor(s); };
      var fractJS = function(v) { return v - Math.floor(v); };
      var sStep = function(e0, e1, x) { var t = clampNum((x - e0) / (e1 - e0), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); };
      var shoreZ5 = function(x) {
        var cove = Math.exp(-Math.pow((x + 3.8) * 0.35, 2.0)) * -1.4 + Math.exp(-Math.pow((x - 4.2) * 0.32, 2.0)) * -1.1;
        return 7.6 + Math.sin(x * 0.24 + 0.4) * 0.38 + Math.cos(x * 0.52) * 0.16 + cove;
      };
      var farZ5 = function(x) {
        var cape = Math.exp(-Math.pow((x - 5.5) * 0.16, 2.0)) * -6.5 + Math.exp(-Math.pow((x + 8.5) * 0.14, 2.0)) * -4.8;
        return 52.0 - (x * x) * 0.022 + Math.sin(x * 0.11 + 0.6) * 2.8 + cape;
      };
      var approxBedY = function(x, z) {
        var sz = shoreZ5(x); var fz = farZ5(x);
        var n1 = 0.5 + 0.25 * Math.sin(x * 0.24 + 1.7) * Math.cos(z * 0.24 + 3.1);
        var n2 = 0.5 + 0.25 * Math.cos(x * 0.58 - 2.4) * Math.sin(z * 0.58 - 1.8);
        var grassEdge = sStep(sz + 0.55, sz - 0.30, z) * (0.22 + n1 * 0.14);
        var bankSlope = sStep(sz - 0.30, sz - 1.80, z) * (0.42 + n2 * 0.16);
        var centerClear = 1.0 - Math.exp(-Math.pow((x + 1.6) / 7.5, 2.0)) * 0.42;
        var farBank = sStep(fz - 1.6, fz + 3.4, z) * (1.85 + n2 * 1.25) * centerClear;
        var midTerrace = sStep(fz + 4.5, fz + 22.0, z) * (2.6 + n1 * 2.1);
        var valleyV = sStep(4.0, 56.0, Math.abs(x + Math.sin(z * 0.008) * 12.0));
        var n3 = 0.5 + 0.25 * Math.sin(x * 0.065 + 4.2) * Math.cos(z * 0.065 + 1.3);
        var nearMtn = sStep(fz + 14.0, fz + 135.0, z) * ((3.6 + valleyV * 10.5) + 3.1 + n3 * 2.6);
        var midMtn = sStep(130.0, 330.0, z) * (11.5 + valleyV * 18.5 + 10.2);
        var farMtn = sStep(280.0, 560.0, z) * (20.5 + 18.0);
        var sideWing = sStep(18.5, 34.0, Math.abs(x)) * sStep(sz, fz + 24.0, z) * (3.2 + n1 * 2.0);
        var edgeDist = Math.min(Math.max(0.0, z - sz), Math.max(0.0, fz - z));
        var basin = -sStep(0.0, 7.2, edgeDist) * (1.75 + n1 * 0.35);
        var rawBed = basin + grassEdge + bankSlope + sStep(32.5, 36.5, z) * (1.18 + n1 * 0.22) + farBank * 0.42 + midTerrace * 0.85 + nearMtn + midMtn + farMtn + sideWing;
        var vistaCorr = sStep(16.5, 11.5, Math.abs(x)) * sStep(12.0, 22.0, z) * sStep(35.0, 31.5, z);
        rawBed = mixNum(rawBed, Math.min(rawBed, -0.35), vistaCorr);
        var houseBench = sStep(18.5, 12.5, Math.abs(x)) * sStep(34.2, 36.8, z) * sStep(46.5, 43.0, z);
        return mixNum(rawBed, 1.15 + n1 * 0.08, houseBench * 0.92);
      };

      var tpl5 = this.spot5Tpl;
      var broadPbr = tpl5.broadPbr;
      var conifPbr = tpl5.conifPbr;
      var ezBroad = tpl5.broad;
      var ezConif = tpl5.conif;
      var ezPinePad = tpl5.pinePad;
      var ezWillow = tpl5.willow;
      var ezBush = tpl5.bush;

      var fallbackTrunk = new THREE.CylinderGeometry(0.18, 0.34, 1.0, 8);
      fallbackTrunk.translate(0.0, 0.5, 0.0);
      var fallbackBroad = new THREE.DodecahedronGeometry(0.55, 2);
      var fallbackConif = new THREE.ConeGeometry(0.52, 1.15, 8);

      var trunkGeo = ezBroad ? ezBroad.branchGeo : fallbackTrunk;
      var broadClusterGeo = ezBroad ? ezBroad.leafGeo : fallbackBroad;
      var conifClusterGeo = ezConif ? ezConif.leafGeo : fallbackConif;
      var pinePadGeo = ezPinePad ? ezPinePad.leafGeo : fallbackConif;
      var willowBranchGeo = ezWillow ? ezWillow.branchGeo : fallbackTrunk;
      var willowLeafGeo = ezWillow ? ezWillow.leafGeo : fallbackBroad;
      var bushLeafGeo = ezBush ? ezBush.leafGeo : fallbackBroad;
      var bushBranchGeo = ezBush ? ezBush.branchGeo : fallbackTrunk;

      var barkMap = (ezBroad && ezBroad.branchMat && ezBroad.branchMat.map) ? ezBroad.branchMat.map : null;
      var barkNorm = (ezBroad && ezBroad.branchMat && ezBroad.branchMat.normalMap) ? ezBroad.branchMat.normalMap : null;
      if (barkMap) { barkMap.wrapS = THREE.RepeatWrapping; barkMap.wrapT = THREE.RepeatWrapping; barkMap.repeat.set(2, 6); }
      if (barkNorm) { barkNorm.wrapS = THREE.RepeatWrapping; barkNorm.wrapT = THREE.RepeatWrapping; barkNorm.repeat.set(2, 6); }

      var trunkMat = new THREE.MeshStandardMaterial({ map: barkMap, normalMap: barkNorm, normalScale: new THREE.Vector2(1.4, 1.4), color: 0xd8d0c4, roughness: 0.88, metalness: 0.02 });
      var broadLeafMat = new THREE.MeshStandardMaterial({ map: broadPbr.map, normalMap: broadPbr.normalMap, normalScale: new THREE.Vector2(1.25, 1.25), alphaTest: 0.42, side: THREE.DoubleSide, roughness: 0.64, emissive: new THREE.Color('#0c1a05'), emissiveIntensity: 0.04, vertexColors: Boolean(ezWillow) });

      var lite5 = this.isLiteMobile;
      var trees = new Array(); var broads = new Array(); var conifs = new Array();
      var tx = -42.0; var row = 0;
      var txStep = 1.75;
      var maxRow5 = 8;
      for (tx = -42.0; tx <= 58.0; tx += txStep) {
        var fzAt = farZ5(tx);
        for (row = 0; row < maxRow5; row++) {
          var seed = fHash(tx * 1.7 + row * 11.3, row * 5.9 + 2.1);
          if (seed < 0.08) continue;
          var xT = tx + (fHash(tx + row, 3.7) - 0.5) * 1.6;
          var inHouseBand = (Math.abs(xT) < 22.0);
          var zBase = inHouseBand ? Math.max(fzAt + 3.5, 55.0) : (fzAt + 1.4);
          var zT = zBase + row * (inHouseBand ? 5.2 : 3.4) + (fHash(row, tx * 2.1) - 0.5) * 1.6;
          if (inHouseBand && zT < 54.0) continue;
          var rawY = approxBedY(xT, zT);
          if (rawY < 0.25) continue;
          var yT = rawY - 0.22;
          var isShoreRow = (row <= 1 && !inHouseBand);
          var isCon = isShoreRow ? (seed > 0.88) : (fHash(xT * 0.9, zT * 1.3) > 0.44);
          var isSak = !isCon && (isShoreRow ? (seed > 0.14) : (fHash(zT * 1.7, xT * 0.7) > 0.48));
          var hT = (isCon ? 7.8 : (isShoreRow ? 5.6 : 6.4)) + seed * (isCon ? 4.8 : 3.6) + row * 0.45;
          var rT = (isCon ? 2.15 : (isShoreRow ? 2.65 : 2.55)) + fractJS(seed * 7.3) * 1.25;
          trees.push({ x: xT, y: yT, z: zT, h: hT, r: rT, isConifer: isCon, isSakura: isSak, seed: seed });
          var clItem = { x: xT, y: yT + hT * (isCon ? 0.54 : 0.52), z: zT, sx: rT * (isCon ? 2.15 : 2.25), sy: hT * (isCon ? 0.68 : 0.62), rot: seed * 6.28, seed: seed, isSakura: isSak, shade: 0.82 + fractJS(seed * 5.3) * 0.28 };
          if (isCon) conifs.push(clItem); else broads.push(clItem);
        }
      }
      var side = -1; var wz = 8.0; var colI = 0;
      for (side = -1; side <= 1; side += 2) {
        for (wz = 8.0; wz <= 54.0; wz += 2.1) {
          var maxCol = side > 0 ? 5 : 3;
          for (colI = 0; colI < maxCol; colI++) {
            var xS = side * (9.8 + colI * 3.4 + fHash(wz, colI) * 1.6);
            var zS = wz + (fHash(colI, wz) - 0.5) * 1.8;
            if (Math.abs(xS) < 22.0 && zS < 54.0) continue;
            var rawYS = approxBedY(xS, zS);
            if (rawYS < 0.22) continue;
            var yS = rawYS - 0.22;
            var seedS = fHash(xS, zS);
            var isConS = colI >= 1 && seedS > 0.42;
            var isSakS = !isConS && (colI === 0 ? seedS > 0.22 : fractJS(seedS * 13.7) > 0.35);
            var hS = (isConS ? 7.6 : 5.8) + seedS * 4.2;
            var rS = 2.4 + fractJS(seedS * 9.1) * 1.25;
            trees.push({ x: xS, y: yS, z: zS, h: hS, r: rS, isConifer: isConS, isSakura: isSakS, seed: seedS });
            var clS = { x: xS, y: yS + hS * (isConS ? 0.54 : 0.52), z: zS, sx: rS * (isConS ? 2.15 : 2.25), sy: hS * (isConS ? 0.68 : 0.62), rot: seedS * 6.28, seed: seedS, isSakura: isSakS, shade: 0.82 + fractJS(seedS * 4.1) * 0.28 };
            if (isConS) conifs.push(clS); else broads.push(clS);
          }
        }
      }
      var bIdx5 = 0;
      var bgTreeCnt5 = 80;
      for (bIdx5 = 0; bIdx5 < bgTreeCnt5; bIdx5++) {
        var rx5 = -46.0 + (bIdx5 % 20) * 6.8 + (fHash(bIdx5, 1.9) - 0.5) * 3.0;
        var rz5 = 56.0 + Math.floor(bIdx5 / 20) * 17.5 + (fHash(bIdx5, 7.3) - 0.5) * 4.5;
        var seedM = fHash(rx5 * 1.3, rz5 * 1.7);
        var yM = approxBedY(rx5, rz5) - 0.35;
        var isConM = seedM > 0.42;
        var isSakM = !isConM && fractJS(seedM * 11.3) > 0.48;
        var hM = (isConM ? 9.8 : 8.2) + fractJS(seedM * 5.7) * 4.6;
        var rM = (isConM ? 2.9 : 3.2) + fractJS(seedM * 9.1) * 1.35;
        trees.push({ x: rx5, y: yM, z: rz5, h: hM, r: rM, isConifer: isConM, isSakura: isSakM, seed: seedM });
        var clM = { x: rx5, y: yM + hM * (isConM ? 0.54 : 0.52), z: rz5, sx: rM * (isConM ? 2.15 : 2.25), sy: hM * (isConM ? 0.68 : 0.62), rot: seedM * 6.28, seed: seedM, isSakura: isSakM, shade: 0.82 + fractJS(seedM * 6.7) * 0.28 };
        if (isConM) conifs.push(clM); else broads.push(clM);
      }

      var buildSnowCap = function(srcGeo, minNy, yLift, xzExp) {
        var pos = srcGeo.attributes.position; var nrm = srcGeo.attributes.normal; var idx = srcGeo.index;
        var outP = new Array(); var outN = new Array();
        var triCnt = idx ? idx.count / 3 : pos.count / 3;
        var tI = 0; var kI = 0;
        for (tI = 0; tI < triCnt; tI++) {
          var i0 = idx ? idx.getX(tI * 3) : tI * 3;
          var i1 = idx ? idx.getX(tI * 3 + 1) : tI * 3 + 1;
          var i2 = idx ? idx.getX(tI * 3 + 2) : tI * 3 + 2;
          if (((nrm.getY(i0) + nrm.getY(i1) + nrm.getY(i2)) / 3.0) < minNy) continue;
          var ids = new Array(i0, i1, i2);
          for (kI = 0; kI < 3; kI++) {
            var vi = ids.at(kI);
            outP.push(pos.getX(vi) * xzExp, pos.getY(vi) + yLift, pos.getZ(vi) * xzExp);
            outN.push(nrm.getX(vi) * 0.4, Math.max(0.75, nrm.getY(vi)), nrm.getZ(vi) * 0.4);
          }
        }
        var gS = new THREE.BufferGeometry();
        gS.setAttribute('position', new THREE.Float32BufferAttribute(outP, 3));
        gS.setAttribute('normal', new THREE.Float32BufferAttribute(outN, 3));
        return gS;
      };

      var dummy = new THREE.Object3D();
      var i = 0;

      // 対岸・山の樹木は22m以遠のため、4方向インポスターで原本本数を維持したまま軽量化
      var snowEdge = 0xe6ecf4;
      var atlas5 = this.bakeSpot5Atlas(new Array(
        { geo: trunkGeo, map: barkMap, edge: 0x5a5048, selfShade: false },
        { geo: broadClusterGeo, map: broadPbr.map, alphaTest: 0.42, edge: 0x9aa094, selfShade: true },
        { geo: conifClusterGeo, map: conifPbr.map, alphaTest: 0.42, edge: 0x8a9a8c, selfShade: true },
        { geo: pinePadGeo, map: conifPbr.map, alphaTest: 0.42, edge: 0x8a9a8c, selfShade: true },
        { geo: buildSnowCap(trunkGeo, 0.38, 0.012, 1.06), map: null, edge: snowEdge, selfShade: false },
        { geo: buildSnowCap(conifClusterGeo, 0.25, 0.022, 1.03), map: null, edge: snowEdge, selfShade: false },
        { geo: buildSnowCap(pinePadGeo, 0.22, 0.028, 1.04), map: null, edge: snowEdge, selfShade: false }
      ));
      var cardTex = atlas5.rt.texture;
      var trunkCardMat = new THREE.MeshStandardMaterial({ map: cardTex, alphaTest: 0.30, vertexColors: true, color: 0xd8d0c4, roughness: 0.88, metalness: 0.02 });
      var leafCardMat = new THREE.MeshStandardMaterial({ map: cardTex, alphaTest: 0.30, vertexColors: true, roughness: 0.70, metalness: 0.0, emissive: new THREE.Color('#0c1a05'), emissiveIntensity: 0.04 });
      var snowCardMat = new THREE.MeshStandardMaterial({ map: cardTex, alphaTest: 0.30, vertexColors: true, color: 0xf4f8ff, roughness: 0.68, metalness: 0.02, emissive: 0x1a2838, emissiveIntensity: 0.14 });
      var trunkItems = new Array();
      for (i = 0; i < trees.length; i++) {
        var trI = trees.at(i);
        trunkItems.push({ x: trI.x, y: trI.y, z: trI.z, sx: trI.r * 0.26 * (gpu.ownVeg ? 8.0 : 1.0), sy: trI.h * 0.64, seed: trI.seed, isConifer: trI.isConifer });
      }
      var trunkCards = this.makeSpot5Cards(root, atlas5, 0, trunkItems, trunkCardMat, -0.30);
      var broadCards = this.makeSpot5Cards(root, atlas5, 1, broads, leafCardMat, 0.0);
      var conifCards = this.makeSpot5Cards(root, atlas5, 2, conifs, leafCardMat, 0.0);
      var branchSnowCards = this.makeSpot5Cards(root, atlas5, 4, trunkItems, snowCardMat, -0.15);
      var conifSnowCards = this.makeSpot5Cards(root, atlas5, 5, conifs, snowCardMat, 0.15);

      var pineSpecs = new Array(
        { x: -16.4, z: 38.2, h: 6.2, lean: 0.32, seed: 1.3 },
        { x: -0.6, z: 39.2, h: 5.4, lean: -0.24, seed: 4.9 },
        { x: 17.6, z: 40.2, h: 6.6, lean: -0.34, seed: 8.7 }
      );
      var pineBranchSegs = new Array(); var pinePadClusters = new Array();
      var pi = 0; var nI = 0; var bgI = 0; var subI = 0;
      for (pi = 0; pi < pineSpecs.length; pi++) {
        var ps = pineSpecs.at(pi);
        var baseYP = approxBedY(ps.x, ps.z) - 0.18;
        var ptsP = new Array();
        for (nI = 0; nI <= 9; nI++) {
          var uP = nI / 9;
          var curveX = Math.sin(uP * Math.PI * 1.65) * ps.lean * 2.1 + uP * ps.lean * 1.2;
          var curveZ = Math.cos(uP * Math.PI * 1.4) * 0.24 - 0.12;
          var radP = 0.28 * Math.pow(1.0 - uP * 0.78, 1.15);
          ptsP.push({ x: ps.x + curveX, y: baseYP + uP * ps.h, z: ps.z + curveZ, r: radP });
          if (nI > 0) pineBranchSegs.push({ p0: ptsP.at(nI - 1), p1: ptsP.at(nI) });
        }
        var boughs = new Array(
          { idx: 3, dx: ps.lean > 0 ? -1.45 : 1.45, dy: 0.22, dz: -0.35, padRx: 1.45, padRy: 0.62 },
          { idx: 4, dx: ps.lean > 0 ? 1.55 : -1.55, dy: 0.28, dz: -0.25, padRx: 1.55, padRy: 0.65 },
          { idx: 5, dx: ps.lean > 0 ? -1.35 : 1.35, dy: 0.32, dz: 0.32, padRx: 1.35, padRy: 0.58 },
          { idx: 6, dx: ps.lean > 0 ? 1.40 : -1.40, dy: 0.34, dz: -0.30, padRx: 1.42, padRy: 0.60 },
          { idx: 7, dx: ps.lean > 0 ? -1.10 : 1.10, dy: 0.36, dz: -0.20, padRx: 1.25, padRy: 0.55 },
          { idx: 8, dx: ps.lean > 0 ? 0.95 : -0.95, dy: 0.32, dz: 0.18, padRx: 1.15, padRy: 0.52 },
          { idx: 9, dx: ps.lean * 0.45, dy: 0.22, dz: -0.08, padRx: 1.48, padRy: 0.68 }
        );
        for (bgI = 0; bgI < boughs.length; bgI++) {
          var bg = boughs.at(bgI); var pSt = ptsP.at(bg.idx);
          var pMid = { x: pSt.x + bg.dx * 0.55, y: pSt.y + bg.dy * 0.35, z: pSt.z + bg.dz * 0.55, r: 0.075 };
          var pEnd = { x: pSt.x + bg.dx, y: pSt.y + bg.dy, z: pSt.z + bg.dz, r: 0.042 };
          pineBranchSegs.push({ p0: pSt, p1: pMid }, { p0: pMid, p1: pEnd });
          for (subI = 0; subI < 4; subI++) {
            var angP = subI * 1.571 + ps.seed + bgI * 0.9;
            var spr = subI === 0 ? 0.0 : 0.42;
            pinePadClusters.push({ x: pEnd.x + Math.cos(angP) * spr, y: pEnd.y + 0.06 + (subI === 0 ? 0.10 : 0.0), z: pEnd.z + Math.sin(angP) * spr, sx: bg.padRx * (subI === 0 ? 1.25 : 0.95), sy: bg.padRy * (subI === 0 ? 1.15 : 0.90), rot: angP, seed: ps.seed + bgI * 1.3 + subI * 0.7, shade: 0.58 + (bg.idx / 9) * 0.42 });
          }
        }
      }
      var pineBranchGeo = new THREE.CylinderGeometry(0.76, 1.0, 1.0, 10);
      pineBranchGeo.translate(0.0, 0.5, 0.0);
      var pineTrunkInst = new THREE.InstancedMesh(pineBranchGeo, trunkMat, Math.max(1, pineBranchSegs.length));
      var pinePadCards = this.makeSpot5Cards(root, atlas5, 3, pinePadClusters, leafCardMat, 0.0);
      var pineSnowCards = this.makeSpot5Cards(root, atlas5, 6, pinePadClusters, snowCardMat, 0.12);
      var upVecP = new THREE.Vector3(0, 1, 0); var dirVecP = new THREE.Vector3();
      for (i = 0; i < pineBranchSegs.length; i++) {
        var seg = pineBranchSegs.at(i);
        var dxP = seg.p1.x - seg.p0.x; var dyP = seg.p1.y - seg.p0.y; var dzP = -(seg.p1.z - seg.p0.z);
        var lenP = Math.max(0.01, Math.hypot(dxP, dyP, dzP));
        dummy.position.set(seg.p0.x, seg.p0.y, -seg.p0.z);
        dirVecP.set(dxP / lenP, dyP / lenP, dzP / lenP);
        dummy.quaternion.setFromUnitVectors(upVecP, dirVecP);
        dummy.scale.set(seg.p0.r, lenP, seg.p0.r);
        dummy.updateMatrix();
        pineTrunkInst.setMatrixAt(i, dummy.matrix);
      }
      pineTrunkInst.instanceMatrix.needsUpdate = true;

      var willows = new Array(
        { x: -10.8, z: 13.5, h: 5.4, r: 3.6, lean: -0.22, seed: 2.1 },
        { x: 11.2, z: 15.2, h: 5.8, r: 3.8, lean: 0.24, seed: 5.4 },
        { x: -13.6, z: 24.5, h: 6.5, r: 4.2, lean: -0.18, seed: 7.8 },
        { x: 13.8, z: 26.8, h: 6.2, r: 4.0, lean: 0.20, seed: 9.3 }
      );
      var willowTrunkInst = new THREE.InstancedMesh(willowBranchGeo, trunkMat, willows.length);
      var willowLeafInst = new THREE.InstancedMesh(willowLeafGeo, broadLeafMat, willows.length);

      var bushes = new Array(); var rocks = new Array(); var ferns = new Array();
      var sx = -16.5;
      for (sx = -16.5; sx <= 16.5; sx += 1.35) {
        var szB = shoreZ5(sx); var bSd = fHash(sx * 2.3, 4.7);
        if (Math.abs(sx) >= 3.6 && bSd > 0.32) {
          var bzB = szB - 0.35 + (fractJS(bSd * 11.0) - 0.5) * 0.6;
          bushes.push({ x: sx, y: Math.max(-0.08, approxBedY(sx, bzB) - 0.12), z: bzB, sx: 1.4 + bSd * 1.3, sy: 0.9 + fractJS(bSd * 7.0) * 0.85, rot: bSd * 6.28 });
        }
      }
      for (sx = -15.5; sx <= 15.5; sx += 1.45) {
        var szK = shoreZ5(sx); var rSd = fHash(sx * 4.1, 9.3);
        if (rSd > 0.36) {
          var rzR = szK + (fractJS(rSd * 13.0) - 0.45) * 1.6;
          rocks.push({ x: sx, y: approxBedY(sx, rzR) - 0.08, z: rzR, sx: 0.35 + rSd * 0.85, sy: 0.25 + fractJS(rSd * 7.0) * 0.48, sz: 0.35 + fractJS(rSd * 19.0) * 0.75, rot: rSd * 6.28 });
        }
      }
      for (sx = -16.0; sx <= 16.0; sx += 0.95) {
        var fSd = fHash(sx * 5.3, 2.9);
        if (Math.abs(sx) >= 3.2 && fSd > 0.38) {
          var fzF = shoreZ5(sx) - 0.55 - fractJS(fSd * 17.0) * 2.2;
          ferns.push({ x: sx, y: approxBedY(sx, fzF) - 0.03, z: fzF, sc: 0.75 + fSd * 0.85, rot: fSd * 6.28 });
        }
      }
      var bushInst = new THREE.InstancedMesh(bushLeafGeo, broadLeafMat, Math.max(1, bushes.length));
      for (i = 0; i < bushes.length; i++) {
        var bs = bushes.at(i);
        dummy.position.set(bs.x, bs.y + bs.sy * 0.42, -bs.z);
        dummy.rotation.set(0, bs.rot, 0);
        dummy.scale.set(bs.sx, bs.sy, bs.sx);
        dummy.updateMatrix();
        bushInst.setMatrixAt(i, dummy.matrix);
      }
      bushInst.instanceMatrix.needsUpdate = true;

      var rockGeo = new THREE.IcosahedronGeometry(1.0, (lite5 && !gpu.isApple) ? 2 : 3);
      var rPos = rockGeo.attributes.position;
      for (i = 0; i < rPos.count; i++) {
        var vxR = rPos.getX(i); var vyR = rPos.getY(i); var vzR = rPos.getZ(i);
        var nR = Math.sin(vxR * 3.1 + vzR * 2.4) * 0.18 + Math.cos(vyR * 4.3 - vxR * 2.7) * 0.14;
        rPos.setXYZ(i, vxR * (1.0 + nR), vyR * (0.68 + nR * 0.7), vzR * (1.0 + nR * 0.9));
      }
      rPos.needsUpdate = true; rockGeo.computeVertexNormals();
      var rockMat = new THREE.MeshStandardMaterial({ map: barkMap, normalMap: barkNorm, normalScale: new THREE.Vector2(1.2, 1.2), color: 0x4a5056, roughness: 0.72, metalness: 0.05 });
      var rockInst = new THREE.InstancedMesh(rockGeo, rockMat, Math.max(1, rocks.length));
      for (i = 0; i < rocks.length; i++) {
        var rk = rocks.at(i);
        dummy.position.set(rk.x, rk.y, -rk.z);
        dummy.rotation.set(0.12, rk.rot, 0.08);
        dummy.scale.set(rk.sx, rk.sy, rk.sz);
        dummy.updateMatrix();
        rockInst.setMatrixAt(i, dummy.matrix);
      }
      rockInst.instanceMatrix.needsUpdate = true;

      var fallenLogs = new Array(
        { x: -7.8, z: 10.6, len: 4.8, rad: 0.85, yaw: 0.42, tilt: 1.46 },
        { x: 8.6, z: 12.2, len: 5.4, rad: 0.92, yaw: -0.55, tilt: -1.48 },
        { x: -11.4, z: 21.0, len: 6.2, rad: 1.05, yaw: 0.28, tilt: 1.50 }
      );
      var logInst = new THREE.InstancedMesh(bushBranchGeo, trunkMat, fallenLogs.length);
      for (i = 0; i < fallenLogs.length; i++) {
        var lg = fallenLogs.at(i);
        dummy.position.set(lg.x, Math.max(-0.12, approxBedY(lg.x, lg.z) + 0.06), -lg.z);
        dummy.rotation.set(0.04, lg.yaw, lg.tilt);
        dummy.scale.set(lg.rad, lg.len, lg.rad);
        dummy.updateMatrix();
        logInst.setMatrixAt(i, dummy.matrix);
      }
      logInst.instanceMatrix.needsUpdate = true;

      var fPos = new Array(); var fNrm = new Array(); var fCols = new Array(); var fIdx = new Array();
      var ffI = 0; var fsI = 0;
      for (ffI = 0; ffI < 11; ffI++) {
        var angF = (ffI / 11) * Math.PI * 2.0 + (ffI % 3) * 0.35;
        var lenF = 0.55 + (ffI % 4) * 0.14; var archF = 0.28 + (ffI % 3) * 0.08;
        var dxF = Math.cos(angF); var dzF = Math.sin(angF);
        for (fsI = 0; fsI < 6; fsI++) {
          var t0 = fsI / 6; var t1 = (fsI + 1) / 6; var tm = (t0 + t1) * 0.5;
          var wF = Math.sin(tm * Math.PI) * 0.16 + 0.015;
          var y0F = Math.sin(t0 * Math.PI * 0.65) * archF; var y1F = Math.sin(t1 * Math.PI * 0.65) * archF;
          var bF = fPos.length / 3; var shF = 0.35 + tm * 0.65;
          fPos.push(dxF * t0 * lenF, y0F, dzF * t0 * lenF, dxF * tm * lenF - dzF * wF, (y0F + y1F) * 0.5 + 0.02, dzF * tm * lenF + dxF * wF, dxF * t1 * lenF, y1F, dzF * t1 * lenF, dxF * tm * lenF + dzF * wF, (y0F + y1F) * 0.5 + 0.02, dzF * tm * lenF - dxF * wF);
          fNrm.push(dxF * 0.25, 0.94, dzF * 0.25, dxF * 0.25, 0.94, dzF * 0.25, dxF * 0.25, 0.94, dzF * 0.25, dxF * 0.25, 0.94, dzF * 0.25);
          fCols.push(shF, shF, shF, shF, shF, shF, shF, shF, shF, shF, shF, shF);
          fIdx.push(bF, bF + 1, bF + 2, bF, bF + 2, bF + 3);
        }
      }
      var fernGeo = new THREE.BufferGeometry();
      fernGeo.setAttribute('position', new THREE.Float32BufferAttribute(fPos, 3));
      fernGeo.setAttribute('normal', new THREE.Float32BufferAttribute(fNrm, 3));
      fernGeo.setAttribute('color', new THREE.Float32BufferAttribute(fCols, 3));
      fernGeo.setIndex(fIdx);
      var fernMat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.42, emissive: new THREE.Color('#284614'), emissiveIntensity: 0.28 });
      var fernInst = new THREE.InstancedMesh(fernGeo, fernMat, Math.max(1, ferns.length));
      for (i = 0; i < ferns.length; i++) {
        var fn = ferns.at(i);
        dummy.position.set(fn.x, fn.y, -fn.z); dummy.rotation.set(0, fn.rot, 0); dummy.scale.set(fn.sc, fn.sc, fn.sc); dummy.updateMatrix();
        fernInst.setMatrixAt(i, dummy.matrix);
      }
      fernInst.instanceMatrix.needsUpdate = true;

      var rPosA = new Array(); var rNrmA = new Array(); var rUvsA = new Array(); var rColsA = new Array(); var rIdxA = new Array();
      var rbI = 0; var rsI = 0;
      var rSeg5 = (lite5 && !gpu.isApple) ? 4 : 7;
      for (rbI = 0; rbI < 22; rbI++) {
        var angR = (rbI / 22) * Math.PI * 2.0 + (rbI % 5) * 0.41;
        var oxR = Math.cos(angR) * (0.02 + (rbI % 4) * 0.022); var ozR = Math.sin(angR) * (0.02 + (rbI % 4) * 0.022);
        var hR = 0.58 + (rbI % 6) * 0.21; var archR = 0.12 + (rbI % 5) * 0.13;
        var wBaseR = 0.0085 + (rbI % 3) * 0.0025; var isDryR = (rbI % 5 === 0);
        var sideXR = -Math.sin(angR); var sideZR = Math.cos(angR); var dirXR = Math.cos(angR); var dirZR = Math.sin(angR);
        var baseVR = rPosA.length / 3;
        for (rsI = 0; rsI <= rSeg5; rsI++) {
          var tR = rsI / rSeg5; var bendR = Math.pow(tR, 2.05) * archR;
          var cxR = oxR + dirXR * bendR; var cyR = -0.14 + tR * hR * (1.0 - tR * 0.14); var czR = ozR + dirZR * bendR;
          var wR = wBaseR * (1.0 - Math.pow(tR, 1.4) * 0.95); var shR = 0.32 + tR * 0.72;
          rPosA.push(cxR - sideXR * wR, cyR, czR - sideZR * wR, cxR + sideXR * wR, cyR, czR + sideZR * wR);
          rNrmA.push(dirXR * 0.35 - sideXR * 0.55, 0.72, dirZR * 0.35 - sideZR * 0.55, dirXR * 0.35 + sideXR * 0.55, 0.72, dirZR * 0.35 + sideZR * 0.55);
          rUvsA.push(0.0, tR, 1.0, tR);
          rColsA.push(isDryR ? shR * 1.15 : shR * 0.88, isDryR ? shR * 0.92 : shR * 1.04, isDryR ? shR * 0.48 : shR * 0.78, isDryR ? shR * 1.15 : shR * 0.88, isDryR ? shR * 0.92 : shR * 1.04, isDryR ? shR * 0.48 : shR * 0.78);
          if (rsI < rSeg5) { var r0 = baseVR + rsI * 2; rIdxA.push(r0, r0 + 1, r0 + 2, r0 + 1, r0 + 3, r0 + 2); }
        }
      }
      var reedGeo = new THREE.BufferGeometry();
      reedGeo.setAttribute('position', new THREE.Float32BufferAttribute(rPosA, 3));
      reedGeo.setAttribute('normal', new THREE.Float32BufferAttribute(rNrmA, 3));
      reedGeo.setAttribute('uv', new THREE.Float32BufferAttribute(rUvsA, 2));
      reedGeo.setAttribute('color', new THREE.Float32BufferAttribute(rColsA, 3));
      reedGeo.setIndex(rIdxA); reedGeo.computeVertexNormals();
      var rcC = document.createElement('canvas'); rcC.width = 64; rcC.height = 128;
      var rcG = rcC.getContext('2d');
      var rcGr = rcG.createLinearGradient(0, 128, 0, 0);
      rcGr.addColorStop(0.0, '#12240c'); rcGr.addColorStop(0.25, '#2b4d18'); rcGr.addColorStop(0.65, '#4e7a28'); rcGr.addColorStop(0.90, '#789e3e'); rcGr.addColorStop(1.0, '#a6b860');
      rcG.fillStyle = rcGr; rcG.fillRect(0, 0, 64, 128);
      rcG.fillStyle = 'rgba(235, 248, 195, 0.48)'; rcG.fillRect(30, 0, 4, 128);
      var reedTex = new THREE.CanvasTexture(rcC); reedTex.colorSpace = THREE.SRGBColorSpace;
      var reedMat = new THREE.MeshStandardMaterial({ map: reedTex, vertexColors: true, roughness: 0.36, emissive: 0x0d1c06, emissiveIntensity: 0.24, side: THREE.DoubleSide });
      var headGeo = new THREE.CylinderGeometry(0.008, 0.024, 0.24, 7);
      var headMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.78 });

      var reedClumps = new Array(); var reedHeads = new Array();
      var rxA = -14.5; var dzA = 0.45;
      var rxStep5 = 0.22; var dzStep5 = 0.24;
      for (rxA = -14.5; rxA <= 14.5; rxA += rxStep5) {
        var szR = shoreZ5(rxA);
        for (dzA = 0.45; dzA <= 7.8; dzA += dzStep5) {
          var zR = szR + dzA;
          var rightIsl = Math.exp(-Math.pow((rxA - 5.2) / 3.8, 2.0) - Math.pow((zR - (szR + 3.8)) / 2.6, 2.0));
          var leftIsl = Math.exp(-Math.pow((rxA + 8.8) / 2.6, 2.0) - Math.pow((zR - (szR + 2.2)) / 2.2, 2.0)) * 0.72;
          var islPatch = Math.max(rightIsl, leftIsl);
          if (islPatch < 0.28) continue;
          var sdR = fHash(rxA * 3.1, zR * 2.7);
          if (sdR < (0.68 - islPatch * 0.58)) continue;
          var pxR = rxA + (fractJS(sdR * 13.0) - 0.5) * 0.18;
          var pzR = zR + (fractJS(sdR * 19.0) - 0.5) * 0.18;
          var scR = 0.82 + fractJS(sdR * 29.0) * 0.72;
          reedClumps.push({ x: pxR, y: 0.0, z: pzR, sc: scR, rot: sdR * 6.283, seed: sdR });
          if (fractJS(sdR * 41.0) > 0.58) {
            var kR = fractJS(sdR * 73.0) > 0.45 ? 0 : (fractJS(sdR * 89.0) > 0.5 ? 1 : 2);
            reedHeads.push({ x: pxR + Math.cos(sdR * 6.28) * 0.05, y: scR * (kR === 1 ? 1.05 : 0.86), z: pzR + Math.sin(sdR * 6.28) * 0.05, sc: scR, kind: kR, seed: sdR });
          }
        }
      }
      var reedInst = new THREE.InstancedMesh(reedGeo, reedMat, Math.max(1, reedClumps.length));
      var headInst = new THREE.InstancedMesh(headGeo, headMat, Math.max(1, reedHeads.length));

      var lpC = document.createElement('canvas'); lpC.width = 128; lpC.height = 128;
      var lpG = lpC.getContext('2d');
      var lpGr = lpG.createRadialGradient(64, 64, 4, 64, 64, 62);
      lpGr.addColorStop(0.0, '#629434'); lpGr.addColorStop(0.65, '#467424'); lpGr.addColorStop(0.90, '#36581c'); lpGr.addColorStop(1.0, '#5a3820');
      lpG.fillStyle = lpGr; lpG.fillRect(0, 0, 128, 128);
      lpG.strokeStyle = 'rgba(175, 215, 115, 0.35)'; lpG.lineWidth = 1.4;
      for (i = 0; i < 16; i++) {
        var aV = (i / 16) * Math.PI * 2.0;
        lpG.beginPath(); lpG.moveTo(64, 64);
        lpG.quadraticCurveTo(64 + Math.cos(aV + 0.12) * 32, 64 + Math.sin(aV + 0.12) * 32, 64 + Math.cos(aV) * 60, 64 + Math.sin(aV) * 60);
        lpG.stroke();
      }
      var lpTex = new THREE.CanvasTexture(lpC); lpTex.colorSpace = THREE.SRGBColorSpace;
      var lpPos = new Array(0, 0.001, 0); var lpNrm = new Array(0, 1, 0); var lpUvs = new Array(0.5, 0.5); var lpIdx = new Array();
      for (i = 0; i <= 22; i++) {
        var uL = i / 22; var angL = 0.22 + uL * (Math.PI * 2.0 - 0.44);
        var radL = 0.17 + Math.sin(uL * Math.PI * 8.0) * 0.006;
        lpPos.push(Math.cos(angL) * radL, 0.016, Math.sin(angL) * radL);
        lpNrm.push(Math.cos(angL) * 0.22, 0.97, Math.sin(angL) * 0.22);
        lpUvs.push(0.5 + Math.cos(angL) * 0.48, 0.5 + Math.sin(angL) * 0.48);
        if (i < 22) lpIdx.push(0, i + 2, i + 1);
      }
      var lilyPadGeo = new THREE.BufferGeometry();
      lilyPadGeo.setAttribute('position', new THREE.Float32BufferAttribute(lpPos, 3));
      lilyPadGeo.setAttribute('normal', new THREE.Float32BufferAttribute(lpNrm, 3));
      lilyPadGeo.setAttribute('uv', new THREE.Float32BufferAttribute(lpUvs, 2));
      lilyPadGeo.setIndex(lpIdx); lilyPadGeo.computeVertexNormals();
      var lilyPadMat = new THREE.MeshStandardMaterial({ map: lpTex, color: 0xffffff, roughness: 0.22, metalness: 0.08, side: THREE.DoubleSide });

      var flPos = new Array(); var flNrm = new Array(); var flIdx = new Array();
      var flLayers = new Array({ count: 10, rBase: 0.015, rTip: 0.068, h: 0.032 }, { count: 8, rBase: 0.010, rTip: 0.048, h: 0.048 }, { count: 6, rBase: 0.005, rTip: 0.026, h: 0.056 });
      var lI = 0; var pI = 0;
      for (lI = 0; lI < flLayers.length; lI++) {
        var ly = flLayers.at(lI);
        for (pI = 0; pI < ly.count; pI++) {
          var aF = (pI / ly.count) * Math.PI * 2.0 + lI * 0.45;
          var caF = Math.cos(aF); var saF = Math.sin(aF); var sxF = -saF * 0.016; var szF = caF * 0.016;
          var bFl = flPos.length / 3;
          flPos.push(caF * ly.rBase, 0.005, saF * ly.rBase, caF * (ly.rBase + ly.rTip) * 0.5 + sxF, ly.h * 0.55, saF * (ly.rBase + ly.rTip) * 0.5 + szF, caF * (ly.rBase + ly.rTip) * 0.5 - sxF, ly.h * 0.55, saF * (ly.rBase + ly.rTip) * 0.5 - szF, caF * ly.rTip, ly.h, saF * ly.rTip);
          flNrm.push(caF * 0.3, 0.9, saF * 0.3, caF * 0.3, 0.9, saF * 0.3, caF * 0.3, 0.9, saF * 0.3, caF * 0.3, 0.9, saF * 0.3);
          flIdx.push(bFl, bFl + 1, bFl + 3, bFl, bFl + 3, bFl + 2);
        }
      }
      var lilyFlowerGeo = new THREE.BufferGeometry();
      lilyFlowerGeo.setAttribute('position', new THREE.Float32BufferAttribute(flPos, 3));
      lilyFlowerGeo.setAttribute('normal', new THREE.Float32BufferAttribute(flNrm, 3));
      lilyFlowerGeo.setIndex(flIdx); lilyFlowerGeo.computeVertexNormals();
      var lilyFlowerMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.28, emissive: 0x22181c, emissiveIntensity: 0.18, side: THREE.DoubleSide });

      var lilyPads3D = new Array(); var lilyFlowers3D = new Array();
      var lxP = -14.5; var lzP = 0.0;
      var liteLily = lite5 && !gpu.isApple;
      var lxStep5 = liteLily ? 0.34 : 0.26; var lzStep5 = liteLily ? 0.36 : 0.28;
      for (lxP = -14.5; lxP <= 14.5; lxP += lxStep5) {
        var szP = shoreZ5(lxP); var fzP = farZ5(lxP);
        for (lzP = szP + 1.2; lzP <= Math.min(38.0, fzP - 2.0); lzP += lzStep5) {
          if (Math.hypot((lxP + 8.6) / 5.8, (lzP - 38.5) / 4.4) < 1.05) continue;
          var chCenter = Math.sin(lzP * 0.15 + 0.5) * 2.4 + Math.cos(lzP * 0.08) * 1.6;
          var chGap = sStep(1.1, 3.8, Math.abs(lxP - chCenter));
          var farOpen = 1.0 - sStep(18.0, 28.0, lzP) * 0.68;
          var colny = ((0.5 + 0.5 * Math.sin(lxP * 0.28 + 1.1) * Math.cos(lzP * 0.24 - 0.6)) * 0.68 + (0.5 + 0.5 * Math.sin(lxP * 0.75 - lzP * 0.52)) * 0.32) * (0.28 + 0.72 * chGap) * farOpen;
          var sdP = fHash(lxP * 5.7, lzP * 4.9);
          if (colny > 0.28 && sdP > (1.0 - colny * 0.94)) {
            var pxP = lxP + (fractJS(sdP * 17.0) - 0.5) * 0.22;
            var pzP = lzP + (fractJS(sdP * 29.0) - 0.5) * 0.22;
            var scP = 0.42 + fractJS(sdP * 43.0) * 0.52;
            lilyPads3D.push({ x: pxP, z: pzP, sc: scP, rot: sdP * 6.283, seed: sdP });
            if (fractJS(sdP * 83.0) > 0.91) lilyFlowers3D.push({ x: pxP, z: pzP, sc: scP * 0.85, seed: sdP });
          }
        }
      }
      var lilyPadInst = new THREE.InstancedMesh(lilyPadGeo, lilyPadMat, Math.max(1, lilyPads3D.length));
      var lilyFlwInst = new THREE.InstancedMesh(lilyFlowerGeo, lilyFlowerMat, Math.max(1, lilyFlowers3D.length));

      var bugCount = 26;
      var bugMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85, side: THREE.DoubleSide });
      var bugInst = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.085, 0.022), bugMat, bugCount);
      var bugs = new Array();
      for (i = 0; i < bugCount; i++) {
        bugs.push({ cx: (Math.random() - 0.5) * 16.0, cz: 9.0 + Math.random() * 18.0, cy: 0.25 + Math.random() * 1.1, spd: 0.8 + Math.random() * 1.1, phase: Math.random() * 6.28 });
      }
      var driftCount = (lite5 && !gpu.isApple) ? 240 : 420;
      var driftMat = new THREE.MeshLambertMaterial({ color: 0xffffff, side: THREE.DoubleSide, transparent: true, opacity: 0.92 });
      var driftInst = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.065, 0.045), driftMat, driftCount);
      var drifts = new Array();
      for (i = 0; i < driftCount; i++) {
        drifts.push({ x: (Math.random() - 0.5) * 32.0, y: Math.random() * 9.5, z: 6.5 + Math.random() * 38.0, spdY: 0.35 + Math.random() * 0.45, phase: Math.random() * 6.283, spin: 1.5 + Math.random() * 2.5, tintRnd: Math.random() });
      }

      var near5 = new Array(pineTrunkInst, willowTrunkInst, willowLeafInst, bushInst, rockInst, logInst, fernInst, reedInst, headInst, lilyPadInst, lilyFlwInst, bugInst, driftInst);
      for (i = 0; i < near5.length; i++) {
        near5.at(i).frustumCulled = false;
        root.add(near5.at(i));
      }
      this.spot5VegCache = {
        root: root, approxBedY: approxBedY, trees: trees, trunkCards: trunkCards, branchSnowCards: branchSnowCards,
        broadCards: broadCards, broads: broads, conifCards: conifCards, conifs: conifs, conifSnowCards: conifSnowCards,
        pinePadCards: pinePadCards, pinePadClusters: pinePadClusters, pineSnowCards: pineSnowCards,
        pineTrunkInst: pineTrunkInst, pineBranchSegs: pineBranchSegs,
        willowTrunkInst: willowTrunkInst, willowLeafInst: willowLeafInst, willows: willows,
        bushInst: bushInst, bushes: bushes, rockMat: rockMat, trunkMat: trunkMat, trunkCardMat: trunkCardMat, snowCardMat: snowCardMat,
        fernInst: fernInst, ferns: ferns, reedInst: reedInst, reedClumps: reedClumps, headInst: headInst, reedHeads: reedHeads,
        lilyPadInst: lilyPadInst, lilyPads3D: lilyPads3D, lilyFlwInst: lilyFlwInst, lilyFlowers3D: lilyFlowers3D,
        bugInst: bugInst, bugMat: bugMat, bugs: bugs, driftInst: driftInst, driftMat: driftMat, drifts: drifts
      };
      if (gpu.isApple) this.spot5VegCache.aquatic = iosVeg.buildAquatic(this, root, shoreZ5);
      // 画像化に使った元の樹木データ(約60万〜105万ポリゴン)を解放する
      for (i = 3; i < 7; i++) atlas5.types.at(i).geo.dispose();
      if (ezBroad) { trunkGeo.dispose(); broadClusterGeo.dispose(); }
      if (ezConif) conifClusterGeo.dispose();
      conifPbr.map.dispose();
      if (conifPbr.normalMap) conifPbr.normalMap.dispose();
      for (i = 0; i < 7; i++) { atlas5.types.at(i).geo = null; atlas5.types.at(i).map = null; }
      this.spot5Tpl = null;
      this.vegGroup.add(root);
    },

    // 原本の魚群挙動: 体のくねり・反転光(平打ち)・水深による色の吸収
    updateSpot5Fish: function(env) {
      var THREE = this.THREE;
      var dummy = new THREE.Object3D();
      var col = new THREE.Color(); var deepCol = new THREE.Color(0x04283c); var flashCol = new THREE.Color(0xbae6fd);
      var t = env.timeSec;
      var p = 0; var v = 0; var si = 0; var mi = 0;
      for (p = 0; p < this.phaseGeos.length; p++) {
        var pAttr = this.phaseGeos.at(p).attributes.position;
        for (v = 0; v < pAttr.count; v++) {
          var bodyU = Math.max(0.0, 0.5 - this.basePosArr.at(v * 3 + 2));
          pAttr.setX(v, this.basePosArr.at(v * 3) + Math.sin(t * 10.5 + p * 1.5708 - bodyU * 5.2) * Math.pow(bodyU, 1.55) * 0.095);
        }
        pAttr.needsUpdate = true;
      }
      var windK = Math.max(0.32, 1.0 - Math.abs(env.windX) / 20.0 * 0.58);
      var opa = Math.min(0.38, (env.polarized > 0.5 ? 0.36 : 0.09) * windK);
      for (si = 0; si < this.schools.length; si++) {
        var sc = this.schools.at(si);
        var w1 = 0.10 * sc.sp.speed; var w2 = 0.075 * sc.sp.speed;
        var a1 = t * w1 + sc.phaseOff; var a2 = t * w2 + sc.phaseOff * 1.7;
        var cx = Math.sin(a1) * 6.2; var cz = 19.0 + Math.sin(a2) * 8.5;
        var vx = Math.cos(a1) * 6.2 * w1; var vz = Math.cos(a2) * 8.5 * w2;
        var vl = Math.max(1e-4, Math.hypot(vx, vz)); var fX = vx / vl; var fZ = vz / vl;
        var flashAmt = Math.pow(Math.max(0.0, Math.sin(t * 0.55 + sc.phaseOff * 3.1)), 24.0) * Math.min(1.0, sc.sp.flashRate * 3.0);
        sc.inst.material.opacity = opa;
        for (mi = 0; mi < sc.members.length; mi++) {
          var mb = sc.members.at(mi);
          var wx = cx + fX * mb.ox * 1.6 - fZ * mb.oz * 0.65;
          var wz = cz + fZ * mb.ox * 1.6 + fX * mb.oz * 0.65;
          var roll = mi * 1.93 + si;
          var flash = Math.max(0.0, Math.sin(t * 5.2 + roll) * 0.32 + flashAmt);
          var wy = -sc.baseDepth + mb.oy;
          var sL = window.checkNogaminWebGPULandHit(5, wx, wz) ? 0.0001 : sc.sp.len * mb.sc;
          dummy.position.set(wx, wy, -wz);
          dummy.rotation.set(0.0, Math.atan2(fX, -fZ), Math.sin(t * 2.1 + roll) * 0.14 + flash * 0.76);
          dummy.scale.set(sL * sc.sp.thick, sL * sc.sp.thick, sL);
          dummy.updateMatrix();
          sc.inst.setMatrixAt(mi, dummy.matrix);
          // 合成側が不透明前提の明るさ補正を行うため、不透明度ぶんを色側で相殺する
          col.setHex(0xffffff).multiplyScalar(env.timeMode > 2.5 ? 0.22 : 1.0).lerp(deepCol, 1.0 - Math.exp(-Math.max(0.18, -wy) * 0.85) * 0.68);
          if (flash > 0.25 && env.timeMode <= 2.5) col.lerp(flashCol, Math.min(0.65, (flash - 0.25) * 0.75));
          sc.inst.setColorAt(mi, col.multiplyScalar(opa));
        }
        sc.inst.instanceMatrix.needsUpdate = true;
        if (sc.inst.instanceColor) sc.inst.instanceColor.needsUpdate = true;
      }
    },

    updateSpot5Environment: function(env) {
      var c = this.spot5VegCache;
      if (!c || !this.scene) return;
      if (!this.sunLight.target.parent) this.scene.add(this.sunLight.target);
      this.sunLight.target.position.set(0, 1.5, -28);
      var s = Math.round(Number(env.season) || 0);
      var tm = Number(env.timeMode) || 0.0;
      var isFog = env.pureFog > 0.45;
      var isStorm = env.thunder > 0.45;
      var isRain = env.rain > 0.35;
      var isSnow = env.snow > 0.45;
      var weathSunK = isStorm ? 0.14 : (isRain ? 0.32 : (isFog ? 0.26 : (isSnow ? 0.42 : 1.0)));
      var weathHemiK = isStorm ? 0.42 : (isRain ? 0.62 : (isFog ? 0.72 : (isSnow ? 0.85 : 1.0)));
      if (tm > 2.5) {
        this.sunLight.position.set(-22, 29, -80);
        this.sunLight.color.setHex(0x7898ce);
        this.sunLight.intensity = 0.55 * weathSunK;
        this.hemiLight.color.setHex(0x182c48);
        this.hemiLight.groundColor.setHex(0x08141e);
        this.hemiLight.intensity = 0.65 * weathHemiK;
        if (this.scene.fog) { this.scene.fog.color.setHex(isFog ? 0x0b131e : 0x060e1a); this.scene.fog.density = isFog ? 0.022 : 0.0018; }
      } else if (tm > 1.5) {
        this.sunLight.position.set(-40, 13, -4);
        this.sunLight.color.setHex(0xff8438);
        this.sunLight.intensity = 2.85 * weathSunK;
        this.hemiLight.color.setHex(0x6474a4);
        this.hemiLight.groundColor.setHex(0x1e1610);
        this.hemiLight.intensity = 1.15 * weathHemiK;
        if (this.scene.fog) { this.scene.fog.color.setHex(isFog ? 0x8e7c7e : 0x7e4e44); this.scene.fog.density = isFog ? 0.024 : 0.0020; }
      } else if (tm > 0.5) {
        this.sunLight.position.set(40, 16, -2);
        this.sunLight.color.setHex(0xffbe72);
        this.sunLight.intensity = 2.65 * weathSunK;
        this.hemiLight.color.setHex(0x84aed8);
        this.hemiLight.groundColor.setHex(0x1c3018);
        this.hemiLight.intensity = 1.25 * weathHemiK;
        if (this.scene.fog) { this.scene.fog.color.setHex(isFog ? 0xa6b2bc : 0x8ea8be); this.scene.fog.density = isFog ? 0.024 : 0.0018; }
      } else {
        var sElev5 = s === 1 ? 42 : (s === 0 ? 35 : (s === 2 ? 28 : 23));
        this.sunLight.position.set(35, sElev5, 2);
        this.sunLight.color.setHex(s === 1 ? 0xfff6e4 : (s === 0 ? 0xfff0d8 : (s === 2 ? 0xffd69e : 0xe8f2ff)));
        this.sunLight.intensity = (s === 1 ? 2.45 : (s === 0 ? 2.15 : (s === 2 ? 2.35 : 2.10))) * weathSunK;
        this.hemiLight.color.setHex(isStorm || isRain ? 0x4c5c6c : (s === 1 ? 0x6ca4d8 : (s === 0 ? 0x8cb8e0 : (s === 2 ? 0x7ca6d4 : 0x94b4d4))));
        this.hemiLight.groundColor.setHex(s === 1 ? 0x081606 : (s === 0 ? 0x12220c : (s === 2 ? 0x1c1006 : 0x24303c)));
        this.hemiLight.intensity = (s === 1 ? 0.34 : (s === 0 ? 0.44 : (s === 2 ? 0.38 : 0.56))) * weathHemiK;
        if (this.scene.fog) { this.scene.fog.color.setHex(isFog ? 0xb4bec6 : (isStorm ? 0x38424e : 0x6492b4)); this.scene.fog.density = isFog ? 0.024 : (isStorm ? 0.011 : 0.00055); }
      }
      this.scene.environmentIntensity = tm > 2.5 ? 0.10 : (isStorm || isRain ? 0.22 : 0.24);
      c.snowCardMat.color.setHex(tm > 2.5 ? 0x4a5c74 : (tm > 1.5 ? 0xffcaa8 : 0xf4f8ff));
    },

    // 季節・時間帯・雨濡れの色を一括設定 (毎フレームの色転送を廃止)
    applySpot5Season: function(season, lDim) {
      var c = this.spot5VegCache;
      if (!c) return;
      var THREE = this.THREE;
      var s = Math.round(Number(season) || 0);
      var dummy = new THREE.Object3D();
      var col = new THREE.Color();
      var fractJS = function(v) { return v - Math.floor(v); };
      var i = 0;
      c.trunkMat.color.setHex(s === 3 ? 0x5c646e : 0xd8d0c4);
      c.trunkCardMat.color.setHex(s === 3 ? 0x5c646e : 0xd8d0c4);
      c.rockMat.color.setHex(s === 3 ? 0xdbe6f2 : 0x4a5056);
      c.branchSnowCards.setVisible(s === 3);
      c.conifSnowCards.setVisible(s === 3);
      c.pineSnowCards.setVisible(s === 3);
      c.broadCards.setVisible(s !== 3);

      for (i = 0; i < c.trunkCards.items.length; i++) {
        col.setHex(c.trunkCards.items.at(i).isConifer ? 0x2c1b10 : 0x3b2c1e).multiplyScalar(lDim);
        c.trunkCards.setColor(i, col);
      }
      c.trunkCards.flush();
      for (i = 0; i < c.pineBranchSegs.length; i++) c.pineTrunkInst.setColorAt(i, col.setHex(0x4a2918).multiplyScalar(lDim));
      if (c.pineTrunkInst.instanceColor) c.pineTrunkInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.pinePadClusters.length; i++) {
        var pcS = c.pinePadClusters.at(i);
        col.setRGB((s === 3 ? 0.06 : 0.03) * pcS.shade, (s === 3 ? 0.18 : 0.15) * pcS.shade, (s === 3 ? 0.10 : 0.06) * pcS.shade);
        c.pinePadCards.setColor(i, col.multiplyScalar(lDim));
      }
      c.pinePadCards.flush();
      for (i = 0; i < c.willows.length; i++) {
        c.willowTrunkInst.setColorAt(i, col.setHex(s === 3 ? 0x7c8690 : 0x4a3928).multiplyScalar(lDim));
        if (s === 0) col.setRGB(0.32, 0.58, 0.16);
        else if (s === 2) col.setRGB(0.86, 0.62, 0.12);
        else col.setRGB(0.18, 0.42, 0.12);
        c.willowLeafInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      if (c.willowTrunkInst.instanceColor) c.willowTrunkInst.instanceColor.needsUpdate = true;
      if (c.willowLeafInst.instanceColor) c.willowLeafInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.reedClumps.length; i++) {
        var rcS = c.reedClumps.at(i);
        if (s === 3) col.setRGB(0.86, 0.90, 0.96);
        else if (s === 2) col.setRGB(0.74, 0.54, 0.24);
        else col.setRGB(0.75 + fractJS(rcS.seed * 7.1) * 0.35, 0.85 + fractJS(rcS.seed * 11.3) * 0.25, 0.68);
        c.reedInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      if (c.reedInst.instanceColor) c.reedInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.reedHeads.length; i++) {
        col.setHex(c.reedHeads.at(i).kind === 0 ? 0x3f2312 : (s >= 2 ? 0xdcd0b8 : 0xa8a47c));
        c.headInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      if (c.headInst.instanceColor) c.headInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.lilyPads3D.length; i++) {
        var lpS = c.lilyPads3D.at(i);
        if (s === 2) col.setRGB(0.28, 0.22, 0.09);
        else col.setRGB(0.07 + fractJS(lpS.seed * 11.0) * 0.09, 0.19 + fractJS(lpS.seed * 17.0) * 0.11, 0.05);
        c.lilyPadInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      if (c.lilyPadInst.instanceColor) c.lilyPadInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.lilyFlowers3D.length; i++) c.lilyFlwInst.setColorAt(i, col.setHex(s === 0 ? 0xf9a8d4 : 0xfff8f6).multiplyScalar(lDim));
      if (c.lilyFlwInst.instanceColor) c.lilyFlwInst.instanceColor.needsUpdate = true;
      for (i = 0; i < c.drifts.length; i++) {
        var drS = c.drifts.at(i);
        if (s === 0) col.setRGB(0.98, 0.76 + drS.tintRnd * 0.16, 0.84 + drS.tintRnd * 0.12);
        else col.setHSL(0.015 + drS.tintRnd * 0.085, 0.86, 0.36 + drS.tintRnd * 0.16);
        c.driftInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      if (c.driftInst.instanceColor) c.driftInst.instanceColor.needsUpdate = true;

      for (i = 0; i < c.broads.length; i++) {
        var br = c.broads.at(i);
        if (s === 0 && br.isSakura) {
          var sTone = fractJS(br.seed * 19.3); var litK = 0.64 + br.shade * 0.24;
          col.setRGB((0.92 - sTone * 0.10) * litK, (0.46 - sTone * 0.14) * litK, (0.62 - sTone * 0.12) * litK);
        } else if (s === 0) {
          var spG = fractJS(br.seed * 11.7);
          col.setRGB((0.18 + spG * 0.14) * br.shade, (0.44 + spG * 0.18) * br.shade, (0.05 + spG * 0.04) * br.shade);
        } else if (s === 2) {
          var kSp = fractJS(Math.floor(br.seed * 10.0) * 0.37 + fractJS(br.seed * 3.1) * 0.25); var litA = 0.62 + br.shade * 0.32;
          if (kSp < 0.38) col.setRGB(0.68 * litA, 0.04 * litA, 0.02 * litA);
          else if (kSp < 0.70) col.setRGB(0.86 * litA, 0.18 * litA, 0.02 * litA);
          else if (kSp < 0.90) col.setRGB(0.88 * litA, 0.52 * litA, 0.03 * litA);
          else col.setRGB(0.42 * litA, 0.14 * litA, 0.03 * litA);
        } else {
          col.setRGB(0.06 * br.shade, 0.24 * br.shade, 0.04 * br.shade);
        }
        c.broadCards.setColor(i, col.multiplyScalar(lDim));
      }
      c.broadCards.flush();

      for (i = 0; i < c.conifs.length; i++) {
        var cf = c.conifs.at(i);
        col.setRGB((s === 3 ? 0.10 : 0.03) * cf.shade, (s === 3 ? 0.22 : 0.15) * cf.shade, (s === 3 ? 0.16 : 0.06) * cf.shade);
        c.conifCards.setColor(i, col.multiplyScalar(lDim));
      }
      c.conifCards.flush();

      for (i = 0; i < c.bushes.length; i++) {
        var bs = c.bushes.at(i); var wScB = s === 3 ? 0.0001 : 1.0;
        dummy.position.set(bs.x, bs.y + bs.sy * 0.42, -bs.z); dummy.rotation.set(0, bs.rot, 0);
        dummy.scale.set(bs.sx * wScB, bs.sy * wScB, bs.sx * wScB); dummy.updateMatrix();
        c.bushInst.setMatrixAt(i, dummy.matrix);
        if (s === 0) col.setRGB(0.28, 0.52, 0.14);
        else if (s === 2) col.setRGB(0.76, 0.28, 0.06);
        else col.setRGB(0.14, 0.34, 0.09);
        c.bushInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      c.bushInst.instanceMatrix.needsUpdate = true;
      if (c.bushInst.instanceColor) c.bushInst.instanceColor.needsUpdate = true;

      for (i = 0; i < c.ferns.length; i++) {
        var fn = c.ferns.at(i); var fSc = s === 3 ? 0.28 : fn.sc;
        dummy.position.set(fn.x, fn.y, -fn.z); dummy.rotation.set(0, fn.rot, 0); dummy.scale.set(fSc, fSc, fSc); dummy.updateMatrix();
        c.fernInst.setMatrixAt(i, dummy.matrix);
        if (s === 0) col.setRGB(0.30, 0.56, 0.14);
        else if (s === 2) col.setRGB(0.68, 0.44, 0.10);
        else if (s === 3) col.setRGB(0.38, 0.28, 0.16);
        else col.setRGB(0.16, 0.38, 0.10);
        c.fernInst.setColorAt(i, col.multiplyScalar(lDim));
      }
      c.fernInst.instanceMatrix.needsUpdate = true;
      if (c.fernInst.instanceColor) c.fernInst.instanceColor.needsUpdate = true;
    },

    updateSpot5Dynamic: function(env) {
      var c = this.spot5VegCache;
      if (!c) return;
      var THREE = this.THREE;
      var dummy = new THREE.Object3D();
      var col = new THREE.Color();
      var timeSec = env.timeSec;
      var wNorm = clampNum(Math.abs(env.windX) / 16.0, 0.0, 1.0);
      var s = Math.round(Number(env.season) || 0);
      var tm = Number(env.timeMode) || 0.0;
      var i = 0;

      for (i = 0; i < c.willows.length; i++) {
        var wl = c.willows.at(i); var wy = c.approxBedY(wl.x, wl.z) - 0.18;
        var swayW = Math.sin(timeSec * (1.0 + wNorm * 1.1) + wl.seed * 5.0) * (0.015 + wNorm * 0.05);
        dummy.position.set(wl.x, wy, -wl.z);
        dummy.rotation.set(0.06, wl.seed * 6.28, wl.lean + swayW);
        dummy.scale.set(wl.r * 0.36, wl.h, wl.r * 0.36);
        dummy.updateMatrix();
        c.willowTrunkInst.setMatrixAt(i, dummy.matrix);
        var winLSc = s === 3 ? 0.0001 : 1.0;
        dummy.position.set(wl.x - wl.lean * wl.h * 0.45, wy + wl.h * 0.56, -wl.z);
        dummy.scale.set(wl.r * 1.45 * winLSc, wl.h * 0.72 * winLSc, wl.r * 1.45 * winLSc);
        dummy.updateMatrix();
        c.willowLeafInst.setMatrixAt(i, dummy.matrix);
      }
      c.willowTrunkInst.instanceMatrix.needsUpdate = true;
      c.willowLeafInst.instanceMatrix.needsUpdate = true;

      for (i = 0; i < c.pinePadClusters.length; i++) {
        var pc = c.pinePadClusters.at(i);
        var pSway = Math.sin(timeSec * (1.1 + wNorm * 1.2) + pc.seed * 3.1) * (0.02 + wNorm * 0.08);
        c.pinePadCards.place(i, pSway);
        if (s === 3) c.pineSnowCards.place(i, pSway);
      }
      c.pinePadCards.flush();
      if (s === 3) c.pineSnowCards.flush();

      for (i = 0; i < c.reedClumps.length; i++) {
        var rc = c.reedClumps.at(i);
        var waveR = Math.sin(timeSec * (1.35 + wNorm * 1.8) + rc.x * 0.85 + rc.z * 0.65);
        var leanR = (0.03 + wNorm * 0.28) * (0.65 + 0.35 * waveR);
        dummy.position.set(rc.x, rc.y, -rc.z);
        dummy.rotation.set(leanR * 0.35, rc.rot, -leanR);
        dummy.scale.set(rc.sc, rc.sc, rc.sc);
        dummy.updateMatrix();
        c.reedInst.setMatrixAt(i, dummy.matrix);
      }
      c.reedInst.instanceMatrix.needsUpdate = true;

      for (i = 0; i < c.reedHeads.length; i++) {
        var rh = c.reedHeads.at(i);
        var waveH = Math.sin(timeSec * (1.35 + wNorm * 1.8) + rh.x * 0.85 + rh.z * 0.65);
        var leanH = (0.03 + wNorm * 0.28) * (0.65 + 0.35 * waveH);
        dummy.position.set(rh.x + leanH * rh.y, rh.y, -rh.z - leanH * 0.3 * rh.y);
        dummy.rotation.set(leanH * 0.35, rh.seed * 6.28, -leanH);
        if (rh.kind === 0) { dummy.scale.set(rh.sc * 0.85, rh.sc * 0.72, rh.sc * 0.85); }
        else { dummy.scale.set(rh.sc * 0.65, rh.sc * 1.25, rh.sc * 0.65); }
        dummy.updateMatrix(); c.headInst.setMatrixAt(i, dummy.matrix);
      }
      c.headInst.instanceMatrix.needsUpdate = true;

      c.lilyPadInst.visible = (s !== 3);
      if (s !== 3) {
        // モバイルは睡蓮を半数ずつ交互に更新 (初回のみ全数)
        var lpStep = (this.isLiteMobile && c.lilyInit) ? 2 : 1;
        c.lilyPhase = lpStep === 2 ? (1 - (c.lilyPhase || 0)) : 0;
        c.lilyInit = true;
        for (i = c.lilyPhase; i < c.lilyPads3D.length; i += lpStep) {
          var lp = c.lilyPads3D.at(i);
          var wyP = Math.sin(lp.z * 0.65 - timeSec * 1.15) * 0.008 * Math.min(1.5, 0.25 + wNorm * 0.5);
          var bobX = Math.sin(timeSec * (1.2 + wNorm * 1.4) + lp.seed * 19.0) * (0.015 + wNorm * 0.045);
          var bobZ = Math.cos(timeSec * (1.0 + wNorm * 1.2) + lp.seed * 13.0) * (0.015 + wNorm * 0.045);
          dummy.position.set(lp.x + bobX, wyP + 0.004, -(lp.z + bobZ));
          dummy.rotation.set(Math.sin(timeSec * 1.5 + lp.seed * 9.0) * 0.04 * (0.3 + wNorm), lp.rot + Math.sin(timeSec * 0.7 + lp.seed * 5.0) * 0.12, Math.cos(timeSec * 1.4 + lp.seed * 7.0) * 0.04 * (0.3 + wNorm));
          dummy.scale.set(lp.sc, lp.sc, lp.sc); dummy.updateMatrix(); c.lilyPadInst.setMatrixAt(i, dummy.matrix);
        }
        c.lilyPadInst.instanceMatrix.needsUpdate = true;
      }

      var showFlw = (s < 2 && tm <= 2.5);
      c.lilyFlwInst.visible = showFlw;
      if (showFlw) {
        for (i = 0; i < c.lilyFlowers3D.length; i++) {
          var lf = c.lilyFlowers3D.at(i);
          var wyF = Math.sin(lf.z * 0.65 - timeSec * 1.15) * 0.008 * Math.min(1.5, 0.25 + wNorm * 0.5);
          var bobXF = Math.sin(timeSec * (1.2 + wNorm * 1.4) + lf.seed * 19.0) * (0.015 + wNorm * 0.045);
          var bobZF = Math.cos(timeSec * (1.0 + wNorm * 1.2) + lf.seed * 13.0) * (0.015 + wNorm * 0.045);
          dummy.position.set(lf.x + bobXF, wyF + 0.036, -(lf.z + bobZF));
          dummy.rotation.set(0, lf.seed * 6.28, 0);
          dummy.scale.set(lf.sc, lf.sc, lf.sc); dummy.updateMatrix(); c.lilyFlwInst.setMatrixAt(i, dummy.matrix);
        }
        c.lilyFlwInst.instanceMatrix.needsUpdate = true;
      }

      c.bugInst.visible = (s !== 3);
      if (s !== 3) {
        var isNightBug = (tm > 2.5);
        c.bugMat.opacity = isNightBug ? 0.95 : 0.78;
        for (i = 0; i < c.bugs.length; i++) {
          var bg = c.bugs.at(i);
          var bx = bg.cx + Math.sin(timeSec * bg.spd + bg.phase) * 2.4 + Math.cos(timeSec * 0.45 + i) * 1.1;
          var bz = bg.cz + Math.cos(timeSec * bg.spd * 0.85 + bg.phase) * 1.8;
          var by = bg.cy + Math.sin(timeSec * 2.4 + bg.phase * 2.0) * 0.24;
          dummy.position.set(bx, by, -bz);
          dummy.rotation.set(0, Math.atan2(Math.cos(timeSec * bg.spd + bg.phase), Math.sin(timeSec * bg.spd * 0.85 + bg.phase)), Math.sin(timeSec * 28.0 + i) * 0.35);
          var bSc = isNightBug ? (0.45 + 0.35 * Math.sin(timeSec * 3.2 + i * 2.7)) : 1.0;
          dummy.scale.set(bSc, bSc, bSc); dummy.updateMatrix(); c.bugInst.setMatrixAt(i, dummy.matrix);
          if (isNightBug) col.setRGB(1.6, 2.2, 0.55);
          else col.setHex(i % 3 === 0 ? 0x0ea5e9 : 0x65a30d);
          c.bugInst.setColorAt(i, col);
        }
        c.bugInst.instanceMatrix.needsUpdate = true;
        if (c.bugInst.instanceColor) c.bugInst.instanceColor.needsUpdate = true;
      }

      var hasDrifts = (s === 0 || s === 2);
      c.driftInst.visible = hasDrifts;
      if (hasDrifts) {
        c.driftMat.opacity = tm > 2.5 ? 0.35 : 0.90;
        var wSignD = env.windX < 0 ? -1.0 : 1.0;
        for (i = 0; i < c.drifts.length; i++) {
          var dr = c.drifts.at(i);
          var fallY = 9.5 - ((dr.y + timeSec * dr.spdY) % 9.5);
          var flutterX = Math.sin(timeSec * dr.spin + dr.phase) * 0.65 + timeSec * wSignD * (0.25 + wNorm * 1.45);
          var dxD = ((dr.x + flutterX + 16.0) % 32.0 + 32.0) % 32.0 - 16.0;
          var dzD = 10.5 + ((dr.z + Math.cos(timeSec * (dr.spin * 0.8) + dr.phase) * 0.55) % 34.0);
          dummy.position.set(dxD, fallY, -dzD);
          dummy.rotation.set(timeSec * dr.spin * 1.4, dr.phase + timeSec * 1.2, Math.sin(timeSec * dr.spin + dr.phase) * 1.1);
          var scD = s === 0 ? 0.52 : 0.85;
          dummy.scale.set(scD, scD, scD);
          dummy.updateMatrix(); c.driftInst.setMatrixAt(i, dummy.matrix);
        }
        c.driftInst.instanceMatrix.needsUpdate = true;
      }
    },

    createSpot8CedarTex512: function() {
      var THREE = this.THREE;
      var c = document.createElement('canvas');
      c.width = 512; c.height = 512;
      var g = c.getContext('2d');
      g.clearRect(0, 0, 512, 512);
      g.strokeStyle = '#2d4a26';
      g.lineWidth = 5;
      var bi = 0;
      for (bi = 0; bi < 14; bi++) {
        var ang = (bi / 14) * Math.PI * 2.0;
        var ex = 256 + Math.cos(ang) * 210;
        var ey = 256 + Math.sin(ang) * 210;
        g.beginPath();
        g.moveTo(256, 256);
        g.lineTo(ex, ey);
        g.stroke();
        g.fillStyle = (bi % 2 === 0) ? '#255233' : '#1b3f27';
        var s = 0;
        for (s = 2; s <= 9; s++) {
          var t = s / 10;
          g.beginPath();
          g.ellipse(256 + (ex - 256) * t, 256 + (ey - 256) * t, 24 * (1.1 - t * 0.6), 10, ang, 0, Math.PI * 2);
          g.fill();
        }
      }
      var tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    },

    createSpot8BroadTex512: function() {
      var THREE = this.THREE;
      var c = document.createElement('canvas');
      c.width = 512; c.height = 512;
      var g = c.getContext('2d');
      g.clearRect(0, 0, 512, 512);
      var i = 0;
      for (i = 0; i < 42; i++) {
        var a = (i / 42) * Math.PI * 2.0;
        var r = 65 + (i % 5) * 34;
        g.fillStyle = (i % 3 === 0) ? '#4f8236' : ((i % 3 === 1) ? '#3b6b28' : '#639642');
        g.beginPath();
        g.ellipse(256 + Math.cos(a) * r, 256 + Math.sin(a) * r, 34, 22, a, 0, Math.PI * 2);
        g.fill();
      }
      var tex = new THREE.CanvasTexture(c);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    },

    buildOrAttachSpot8Vegetation: function() {
      var THREE = this.THREE;
      if (this.spot8VegCache) {
        this.vegGroup.add(this.spot8VegCache.root);
        return;
      }
      var root = new THREE.Group();
      var fHash = function(x, y) { var s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123; return s - Math.floor(s); };
      var cedarTex = this.createSpot8CedarTex512();
      var broadTex = this.createSpot8BroadTex512();

      var trunkGeo = new THREE.CylinderGeometry(0.16, 0.34, 1.0, 7);
      trunkGeo.translate(0.0, 0.5, 0.0);
      var conifGeo = new THREE.ConeGeometry(0.56, 1.25, 7);
      var broadGeo = new THREE.DodecahedronGeometry(0.55, 1);
      var underGeo = new THREE.ConeGeometry(0.32, 0.6, 5);
      var sprayGeo = new THREE.PlaneGeometry(0.28, 0.28);

      var trunkMat = new THREE.MeshStandardMaterial({ color: 0x35271e, roughness: 0.92 });
      var conifMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: cedarTex, roughness: 0.78 });
      var broadMat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: broadTex, roughness: 0.72 });
      var underMat = new THREE.MeshStandardMaterial({ color: 0x2c5a2a, roughness: 0.76 });
      var snowMat = new THREE.MeshStandardMaterial({ color: 0xf2f7ff, roughness: 0.68 });
      var sprayMat = new THREE.MeshBasicMaterial({ color: 0xeef8ff, transparent: true, opacity: 0.42, depthWrite: false, side: THREE.DoubleSide });
      var occMat = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, side: THREE.DoubleSide });

      // 巨岩4個の透明遮蔽メッシュ (WGSL mapRocksOnly と1:1同期・魚群/杉を後ろに隠す)
      var boulders = new Array(
        { x: -6.8, y: 0.35, z: 16.2, rx: 3.4, ry: 1.8, rz: 2.8 },
        { x: 10.8, y: 0.92, z: 22.2, rx: 4.6, ry: 2.7, rz: 3.7 },
        { x: -31.5, y: 1.35, z: 36.0, rx: 5.6, ry: 3.4, rz: 4.6 },
        { x: -8.2, y: 1.12, z: 37.5, rx: 4.9, ry: 2.8, rz: 3.9 }
      );
      var bGeo = new THREE.IcosahedronGeometry(1.0, 2);
      var bi = 0;
      for (bi = 0; bi < boulders.length; bi++) {
        var b = boulders.at(bi);
        var bMesh = new THREE.Mesh(bGeo, occMat);
        bMesh.position.set(b.x, b.y, -b.z);
        bMesh.scale.set(b.rx * 0.92, b.ry * 0.92, b.rz * 0.92);
        root.add(bMesh);
      }

      // 渓谷両岸の森林 (スギ・ヒノキ・モミ・広葉樹) InstancedMesh 一括構築
      var conifs = new Array(); var broads = new Array(); var unders = new Array();
      var ti = 0;
      for (ti = 0; ti < 84; ti++) {
        var side = (ti % 2 === 0) ? -1.0 : 1.0;
        var row = Math.floor(ti / 2);
        var tz = 14.0 + (row % 14) * 5.2 + (fHash(ti, 3.1) - 0.5) * 2.4;
        var band = Math.floor(row / 14);
        var tx = side * (11.5 + band * 5.2 + fHash(ti, 7.9) * 3.8);
        var sd = fHash(tx * 1.1, tz * 1.3);
        var isBroad = (sd > 0.68);
        var th = (isBroad ? 7.2 : 11.5) + sd * 5.8;
        var ty = 0.8 + band * 2.2 + sd * 1.2;
        if (isBroad) broads.push({ x: tx, y: ty, z: tz, h: th, r: 2.6 + sd * 1.2, sd: sd });
        else conifs.push({ x: tx, y: ty, z: tz, h: th, r: 2.2 + sd * 1.1, sd: sd });
        if (band === 0) unders.push({ x: tx - side * 1.4, y: ty - 0.3, z: tz + 0.6, s: 0.9 + sd * 0.8 });
      }

      var dummy = new THREE.Object3D();
      var i = 0;
      var trunkInst = new THREE.InstancedMesh(trunkGeo, trunkMat, Math.max(1, conifs.length + broads.length));
      var conifInst = new THREE.InstancedMesh(conifGeo, conifMat, Math.max(1, conifs.length));
      var conifSnowInst = new THREE.InstancedMesh(conifGeo, snowMat, Math.max(1, conifs.length));
      var broadInst = new THREE.InstancedMesh(broadGeo, broadMat, Math.max(1, broads.length));
      var underInst = new THREE.InstancedMesh(underGeo, underMat, Math.max(1, unders.length));

      for (i = 0; i < conifs.length; i++) {
        var cf = conifs.at(i);
        dummy.position.set(cf.x, cf.y, -cf.z);
        dummy.rotation.set(0, cf.sd * 6.28, 0);
        dummy.scale.set(0.9, cf.h * 0.72, 0.9);
        dummy.updateMatrix();
        trunkInst.setMatrixAt(i, dummy.matrix);
        dummy.position.set(cf.x, cf.y + cf.h * 0.56, -cf.z);
        dummy.scale.set(cf.r * 2.1, cf.h * 0.66, cf.r * 2.1);
        dummy.updateMatrix();
        conifInst.setMatrixAt(i, dummy.matrix);
        dummy.position.y += 0.35;
        dummy.scale.set(cf.r * 1.95, cf.h * 0.42, cf.r * 1.95);
        dummy.updateMatrix();
        conifSnowInst.setMatrixAt(i, dummy.matrix);
      }
      for (i = 0; i < broads.length; i++) {
        var br = broads.at(i);
        dummy.position.set(br.x, br.y, -br.z);
        dummy.rotation.set(0, br.sd * 6.28, 0);
        dummy.scale.set(0.85, br.h * 0.65, 0.85);
        dummy.updateMatrix();
        trunkInst.setMatrixAt(conifs.length + i, dummy.matrix);
        dummy.position.set(br.x, br.y + br.h * 0.62, -br.z);
        dummy.scale.set(br.r * 2.3, br.h * 0.48, br.r * 2.3);
        dummy.updateMatrix();
        broadInst.setMatrixAt(i, dummy.matrix);
      }
      for (i = 0; i < unders.length; i++) {
        var un = unders.at(i);
        dummy.position.set(un.x, un.y, -un.z);
        dummy.scale.set(un.s * 1.4, un.s, un.s * 1.4);
        dummy.updateMatrix();
        underInst.setMatrixAt(i, dummy.matrix);
      }
      trunkInst.instanceMatrix.needsUpdate = true;
      conifInst.instanceMatrix.needsUpdate = true;
      conifSnowInst.instanceMatrix.needsUpdate = true;
      conifSnowInst.visible = false;
      broadInst.instanceMatrix.needsUpdate = true;
      underInst.instanceMatrix.needsUpdate = true;

      // 岩飛沫パーティクル (原本の丸い水滴・放物線運動。モバイルは900個)
      var dc = document.createElement('canvas'); dc.width = 64; dc.height = 64;
      var dg = dc.getContext('2d'); dg.clearRect(0, 0, 64, 64);
      var dr = dg.createRadialGradient(32, 32, 0.5, 32, 32, 22);
      dr.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)'); dr.addColorStop(0.35, 'rgba(235, 248, 255, 0.85)'); dr.addColorStop(0.75, 'rgba(200, 232, 248, 0.22)'); dr.addColorStop(1.0, 'rgba(180, 220, 240, 0.0)');
      dg.fillStyle = dr; dg.fillRect(0, 0, 64, 64);
      var dropTex = new THREE.CanvasTexture(dc); dropTex.colorSpace = THREE.SRGBColorSpace;
      sprayMat = new THREE.MeshBasicMaterial({ map: dropTex, color: 0xffffff, transparent: true, opacity: 0.90, depthWrite: false, side: THREE.DoubleSide, fog: false });
      if (!gpu.ownVeg) sprayMat.blending = THREE.AdditiveBlending;
      sprayGeo = new THREE.PlaneGeometry(1, 1);
      var sprayCount = this.isLiteMobile ? 900 : 1800;
      var sprayInst = new THREE.InstancedMesh(sprayGeo, sprayMat, sprayCount);
      sprayInst.frustumCulled = false; sprayInst.renderOrder = 2; sprayInst.userData.soft = true;
      var rockD = function(x, y, z) {
        var d = 99.0; var k = 0;
        for (k = 0; k < boulders.length; k++) { var bo = boulders.at(k); d = Math.min(d, (Math.hypot((x - bo.x) / bo.rx, (y - bo.y) / bo.ry, (z - bo.z) / bo.rz) - 1.08) * Math.min(bo.rx, bo.ry, bo.rz) * 0.74); }
        return d;
      };
      var contacts = new Array(); var scan = new Array(new Array(-6.8, 16.2, 4.2, 3.6), new Array(10.8, 22.2, 5.5, 4.6), new Array(-8.2, 37.5, 5.8, 4.8)); var gx = 0; var gz = 0;
      for (i = 0; i < scan.length; i++) {
        var sr = scan.at(i);
        for (gz = sr.at(1) - sr.at(3); gz <= sr.at(1) + sr.at(3); gz += 0.22) for (gx = sr.at(0) - sr.at(2); gx <= sr.at(0) + sr.at(2); gx += 0.22) {
          var d0 = rockD(gx, 0.05, gz); if (d0 <= -0.18 || d0 >= 0.22) continue;
          var nx = rockD(gx + 0.15, 0.05, gz) - rockD(gx - 0.15, 0.05, gz); var nz = rockD(gx, 0.05, gz + 0.15) - rockD(gx, 0.05, gz - 0.15); var nl = Math.hypot(nx, nz) || 1.0;
          contacts.push({ x: gx, z: gz, nx: nx / nl, nz: nz / nl, power: Math.max(0.15, (-nz / nl) * 0.85 + 0.25) });
        }
      }
      var respawn = function(p, first) {
        var pt = contacts.at(Math.floor(Math.random() * contacts.length)); var spd = (0.65 + Math.random() * 1.45) * pt.power;
        p.x = pt.x + (Math.random() - 0.5) * 0.22; p.z = pt.z + (Math.random() - 0.5) * 0.22; p.y = 0.02 + Math.random() * 0.08;
        p.vx = pt.nx * spd + (Math.random() - 0.5) * 0.55; p.vy = (1.1 + Math.random() * 2.1) * Math.sqrt(pt.power); p.vz = pt.nz * spd * 0.6 + 0.45 + (Math.random() - 0.5) * 0.45;
        p.life = 0.28 + Math.random() * 0.34; p.age = first ? Math.random() * p.life : 0.0;
        p.size = 0.014 + Math.pow(Math.random(), 2.2) * 0.032; p.rot = Math.random() * 6.283; p.glint = 0.72 + Math.random() * 0.45;
        return p;
      };
      var sprayData = new Array(); var white8 = new THREE.Color(0xffffff);
      for (i = 0; i < sprayCount; i++) { sprayData.push(respawn({}, true)); sprayInst.setColorAt(i, white8); }

      root.add(trunkInst, conifInst, conifSnowInst, broadInst, underInst, sprayInst);
      this.spot8VegCache = {
        root: root, conifMat: conifMat, conifSnowInst: conifSnowInst,
        broadInst: broadInst, broads: broads, underMat: underMat,
        sprayInst: sprayInst, sprayMat: sprayMat, sprayData: sprayData, sprayRespawn: respawn, sprayRock: rockD, sprayTime: -1
      };
      this.vegGroup.add(root);
    },

    applySpot8Season: function(season) {
      var c = this.spot8VegCache;
      if (!c) return;
      var THREE = this.THREE;
      var s = Math.round(Number(season) || 0);
      c.conifMat.color.setHex(s === 3 ? 0x627470 : (s === 2 ? 0x2f5232 : 0x264e32));
      c.conifSnowInst.visible = (s === 3);
      c.broadInst.visible = (s !== 3);
      c.underMat.color.setHex(s >= 2 ? 0x6b5a34 : 0x2c5a2a);
      var col = new THREE.Color();
      var i = 0;
      for (i = 0; i < c.broads.length; i++) {
        var br = c.broads.at(i);
        if (s === 0) col.setHex(br.sd > 0.82 ? 0xebb4c8 : 0x4b8236);
        else if (s === 1) col.setHex(0x285a2a);
        else if (s === 2) col.setHex(br.sd > 0.82 ? 0xc8421a : 0xd68c24);
        else col.setHex(0x5a524c);
        c.broadInst.setColorAt(i, col);
      }
      if (c.broadInst.instanceColor) c.broadInst.instanceColor.needsUpdate = true;
    },

    updateSpot8Spray: function(timeSec, waveAmp, timeMode, windX) {
      var c = this.spot8VegCache;
      if (!c) return;
      var THREE = this.THREE; var dummy = new THREE.Object3D(); var col = new THREE.Color(); var i = 0;
      var dt = c.sprayTime < 0 ? 0.016 : clampNum(timeSec - c.sprayTime, 0.0, 0.05); c.sprayTime = timeSec;
      var surge = 1.0 + Math.min(0.75, waveAmp * 0.32); var lum = timeMode > 2.5 ? 0.26 : (timeMode > 1.5 ? 0.85 : 1.08);
      for (i = 0; i < c.sprayData.length; i++) {
        var p = c.sprayData.at(i);
        p.age += dt * surge;
        if (p.age >= p.life || p.y < -0.02) c.sprayRespawn(p, false);
        p.vy -= 8.8 * dt; p.vx += windX * 0.02 * dt;
        p.x += p.vx * dt; p.y += p.vy * dt; p.z += p.vz * dt * surge;
        var env = Math.sin(clampNum(p.age / p.life, 0.0, 1.0) * Math.PI);
        var sc = c.sprayRock(p.x, p.y, p.z) < -0.12 ? 0.0001 : p.size * (0.5 + 0.7 * env) * (0.85 + waveAmp * 0.22);
        dummy.position.set(p.x, p.y, -p.z);
        dummy.quaternion.copy(this.camera.quaternion); dummy.rotateZ(p.rot);
        dummy.scale.set(sc, sc * (1.0 + Math.min(1.8, Math.abs(p.vy) * 0.45)), 1.0);
        dummy.updateMatrix();
        c.sprayInst.setMatrixAt(i, dummy.matrix);
        var b = lum * p.glint * env;
        if (timeMode > 2.5) col.setRGB(b * 0.55, b * 0.72, b); else if (timeMode > 1.5) col.setRGB(b * 1.05, b * 0.74, b * 0.56); else col.setRGB(b * 0.94, b * 0.98, b * 1.05);
        c.sprayInst.setColorAt(i, col);
      }
      c.sprayInst.instanceMatrix.needsUpdate = true;
      c.sprayInst.instanceColor.needsUpdate = true;
    },

    dispose: function() {
      if (this.renderer && typeof this.renderer.dispose === 'function') {
        try { this.renderer.dispose(); } catch (e) {}
      }
      this.renderer = null;
      this.ready = false;
      this.started = false;
      this.activeSpot = -1;
      this.spot5VegCache = null;
      this.spot5Tpl = null;
      this.spot5PrepStarted = false;
    }
  };

  /* ==========================================================================
   * 8-B. iOS系 (iPadOS / iOS) 専用レンダラー (SPOT 4・5・7・8・9・10 の魚群/植生/粒子/カモメ)
   *      Three.jsの描画機能・シェーダー・GPU接続を一切使わず、背景と同じ接続上の
   *      シェーダー1個・パイプライン2個 (不透明用/半透明用) で木/水草/魚群/落葉を描く。
   *      Three.jsとEZTreeは形状と配置の計算 (CPU) にのみ使用する。PC/Androidは不使用。
   * ========================================================================== */
  var IOS_VEG_WGSL_SRC =
    'struct Mat { color: vec4<f32>, emis: vec4<f32>, prm: vec4<f32> };' +
    'struct Frame { vp: mat4x4<f32>, cam: vec4<f32>, sunDir: vec4<f32>, sunCol: vec4<f32>, hemiS: vec4<f32>, hemiG: vec4<f32>, fog: vec4<f32>, mats: array<Mat, 64> };' +
    'struct Inst { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, col: vec4<f32> };' +
    '@group(0) @binding(0) var<uniform> f: Frame;' +
    '@group(0) @binding(1) var<storage, read> insts: array<Inst>;' +
    '@group(0) @binding(2) var t_arr: texture_2d_array<f32>;' +
    '@group(0) @binding(3) var t_atlas: texture_2d<f32>;' +
    '@group(0) @binding(4) var s_tex: sampler;' +
    'struct VOut { @builtin(position) pos: vec4<f32>, @location(0) nrm: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) col: vec3<f32>, @location(3) wpos: vec3<f32>, @location(4) @interpolate(flat) mi: u32 };' +
    '@vertex fn vs_main(@builtin(instance_index) ii: u32, @location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) vc: vec3<f32>) -> VOut {' +
      'let q = insts[ii]; let p4 = vec4<f32>(p, 1.0);' +
      'let w = vec3<f32>(dot(q.r0, p4), dot(q.r1, p4), dot(q.r2, p4));' +
      'let s2 = max(q.r0.xyz * q.r0.xyz + q.r1.xyz * q.r1.xyz + q.r2.xyz * q.r2.xyz, vec3<f32>(0.00000001));' +
      'let nn = n / s2;' +
      'var o: VOut; o.pos = f.vp * vec4<f32>(w, 1.0);' +
      'o.nrm = vec3<f32>(dot(q.r0.xyz, nn), dot(q.r1.xyz, nn), dot(q.r2.xyz, nn));' +
      'o.uv = uv; o.col = vc * q.col.rgb; o.wpos = w; o.mi = u32(q.col.w + 0.5); return o;' +
    '}' +
    '@fragment fn fs_main(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {' +
      'let m = f.mats[min(i.mi, 63u)];' +
      'let ta = textureSample(t_arr, s_tex, i.uv, i32(max(m.prm.x, 0.0)));' +
      'let tb = textureSample(t_atlas, s_tex, i.uv);' +
      'var t = select(ta, tb, m.prm.y > 0.5);' +
      't = select(t, vec4<f32>(1.0), m.prm.x < -0.5 && m.prm.y < 0.5);' +
      'if (t.a <= m.emis.w) { discard; }' +
      'let alb = t.rgb * i.col * m.color.rgb;' +
      'let n0 = normalize(i.nrm + vec3<f32>(0.0, 0.00001, 0.0));' +
      'let n = select(-n0, n0, ff);' +
      'let v = f.cam.xyz - i.wpos; let dist = length(v);' +
      'let nl = max(dot(n, f.sunDir.xyz), 0.0);' +
      'let hemi = mix(f.hemiG.rgb, f.hemiS.rgb, 0.5 + 0.5 * n.y);' +
      'let h = normalize(v / max(dist, 0.001) + f.sunDir.xyz);' +
      'let spec = pow(max(dot(n, h), 0.0), 24.0) * 0.05 * nl;' +
      'var c = alb * (f.sunCol.rgb * nl + hemi) * 0.3183099 + f.sunCol.rgb * spec * 0.3183099 + m.emis.rgb;' +
      'c = select(c, alb, m.prm.z > 0.5);' +
      'let fogK = 1.0 - exp(-f.fog.w * f.fog.w * dist * dist);' +
      'c = mix(c, f.fog.rgb, clamp(fogK, 0.0, 1.0));' +
      'if (m.color.w <= 0.0) { return vec4<f32>(0.0); }' + // 見えない遮蔽岩 (深度のみ書き込み)
      'let a = m.color.w * select(1.0, t.a, m.prm.w > 0.5);' +
      'if (f.sunDir.w > 0.5) {' + // SPOT 5以外: PC版(キャンバス転送)と同じ色になる変換
        'let pre = max(c, vec3<f32>(0.0)) * a;' +
        'let en = min(select(1.055 * pow(max(pre, vec3<f32>(0.000001)), vec3<f32>(0.4166667)) - vec3<f32>(0.055), pre * 12.92, pre <= vec3<f32>(0.0031308)), vec3<f32>(1.0));' +
        'let un = min(en / max(a, 0.0001), vec3<f32>(1.0));' +
        'return vec4<f32>(select(pow((un + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), un / 12.92, un <= vec3<f32>(0.04045)), a);' +
      '}' +
      'return vec4<f32>(max(c, vec3<f32>(0.0)) * select(a, t.a, m.prm.w > 0.5), a);' +
    '}';

  var iosVeg = {
    TS: 256,
    dev: null, pipe: null, pipeBlend: null, bgl: null, pipeStarted: false, sampler: null,
    vbuf: null, ibuf: null, inst: null, ubuf: null, arrTex: null, atlasTex: null, depthTex: null, depthKey: '',
    bind: null, draws: new Array(), key: '', atlasData: null, instData: null, uData: new Float32Array(40 + 64 * 12),
    toLin: null, toSrgb: null, failed: false,

    tables: function() {
      if (this.toLin) return;
      this.toLin = new Float32Array(256);
      this.toSrgb = new Uint8Array(4097);
      var i = 0;
      for (i = 0; i < 256; i++) { var s = i / 255; this.toLin[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4); }
      for (i = 0; i <= 4096; i++) { var l = i / 4096; this.toSrgb[i] = Math.round(255 * (l <= 0.0031308 ? l * 12.92 : 1.055 * Math.pow(l, 1 / 2.4) - 0.055)); }
    },

    // Three.jsの描画関数だけを置き換える代役 (形状計算側の既存コードはそのまま使う)
    makeStub: function(THREE) {
      var self = this;
      return {
        isIosStub: true,
        coordinateSystem: THREE.WebGPUCoordinateSystem,
        setPixelRatio: function() {}, setClearColor: function() {}, setSize: function() {}, setRenderTarget: function() {}, dispose: function() {},
        render: function(scene, camera) { self.draw(threeLayer, camera); }
      };
    },

    // 画像を256x256・上下反転済みRGBAへ変換し、透明部を平均色で埋める
    readImage: function(img) {
      var T = this.TS;
      var c = document.createElement('canvas'); c.width = T; c.height = T;
      var g = c.getContext('2d', { willReadFrequently: true });
      g.clearRect(0, 0, T, T);
      try { if (img && img.width > 0) g.drawImage(img, 0, 0, T, T); else { g.fillStyle = '#808080'; g.fillRect(0, 0, T, T); } } catch (e) {}
      var src = g.getImageData(0, 0, T, T).data;
      var out = new Uint8Array(T * T * 4);
      var r = 0; var gg = 0; var b = 0; var n = 0; var y = 0; var x = 0;
      for (y = 0; y < T; y++) {
        for (x = 0; x < T; x++) {
          var si = ((T - 1 - y) * T + x) * 4; var di = (y * T + x) * 4;
          out[di] = src[si]; out[di + 1] = src[si + 1]; out[di + 2] = src[si + 2]; out[di + 3] = src[si + 3];
          if (src[si + 3] > 127) { r += src[si]; gg += src[si + 1]; b += src[si + 2]; n++; }
        }
      }
      if (n > 0) {
        r = Math.round(r / n); gg = Math.round(gg / n); b = Math.round(b / n);
        for (x = 0; x < out.length; x += 4) if (out[x + 3] < 8) { out[x] = r; out[x + 1] = gg; out[x + 2] = b; }
      }
      c.width = 1; c.height = 1;
      return out;
    },

    halve: function(px, w, h) {
      var W = Math.max(1, w >> 1); var H = Math.max(1, h >> 1);
      var o = new Uint8Array(W * H * 4); var x = 0; var y = 0; var k = 0;
      for (y = 0; y < H; y++) {
        for (x = 0; x < W; x++) {
          var a0 = (y * 2 * w + x * 2) * 4; var a1 = a0 + (w > 1 ? 4 : 0); var a2 = a0 + (h > 1 ? w * 4 : 0); var a3 = a2 + (w > 1 ? 4 : 0);
          var d = (y * W + x) * 4;
          for (k = 0; k < 4; k++) o[d + k] = (px[a0 + k] + px[a1 + k] + px[a2 + k] + px[a3 + k] + 2) >> 2;
        }
      }
      return { px: o, w: W, h: H };
    },

    upload: function(tex, px, w, h, layer, levels) {
      var cur = { px: px, w: w, h: h }; var l = 0;
      for (l = 0; l < levels; l++) {
        this.dev.queue.writeTexture({ texture: tex, mipLevel: l, origin: { x: 0, y: 0, z: layer } }, cur.px, { bytesPerRow: cur.w * 4, rowsPerImage: cur.h }, { width: cur.w, height: cur.h, depthOrArrayLayers: 1 });
        cur = this.halve(cur.px, cur.w, cur.h);
      }
    },

    // 原本 sdAquaticCluster3D (ガマ・ヨシ・スゲ・アヤメ・イ草) を立体化。水面下の茎は水の色へ溶かす
    buildAquatic: function(layer, root, shoreZ) {
      var THREE = layer.THREE;
      var fr = function(v) { return v - Math.floor(v); };
      var hash = function(x, y) { return fr(Math.sin(x * 127.1 + y * 311.7) * 43758.5453123); };
      var DEPTH = 0.42;
      var kinds = new Array(
        { n: 6, h0: 1.02, h1: 0.66, w: 0.017, arch: 0.20, lo: new Array(0.05, 0.24, 0.04), hi: new Array(0.26, 0.50, 0.10), head: 'gama', hc: new Array(0.16, 0.08, 0.04) },
        { n: 7, h0: 1.28, h1: 0.78, w: 0.012, arch: 0.22, lo: new Array(0.14, 0.34, 0.06), hi: new Array(0.42, 0.56, 0.16), head: 'plume', hc: new Array(0.72, 0.62, 0.42) },
        { n: 12, h0: 0.42, h1: 0.36, w: 0.012, arch: 0.36, lo: new Array(0.02, 0.16, 0.03), hi: new Array(0.14, 0.36, 0.07), head: '', hc: null },
        { n: 7, h0: 0.74, h1: 0.44, w: 0.020, arch: 0.15, lo: new Array(0.05, 0.24, 0.04), hi: new Array(0.26, 0.50, 0.10), head: 'iris', hc: new Array(0.52, 0.29, 0.75) },
        { n: 9, h0: 0.56, h1: 0.42, w: 0.009, arch: 0.07, lo: new Array(0.02, 0.16, 0.03), hi: new Array(0.14, 0.36, 0.07), head: 'cap', hc: new Array(0.20, 0.11, 0.05) }
      );
      var deep = new Array(0.012, 0.050, 0.052);
      var mat = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.5, emissive: 0x0d1c06, emissiveIntensity: 0.18 });
      var items = new Array(new Array(), new Array(), new Array(), new Array(), new Array());
      var x = 0; var dz = 0; var k = 0; var i = 0;
      // 原本の水面影・映り込みと同じ「アシ帯」の式で配置し、正面の釣り座は空ける
      for (x = -15.0; x <= 15.0; x += 0.62) {
        for (dz = 0.25; dz <= 8.0; dz += 0.62) {
          var z = shoreZ(x) + dz;
          var lane = 2.65 + clampNum(dz * 0.22, 0.0, 3.6);
          var side = clampNum((Math.abs(x - Math.sin(z * 0.12) * 1.1) - lane + 0.5) / 1.6, 0.0, 1.0);
          var patch = clampNum(((0.5 + 0.5 * Math.sin(x * 0.48 + 1.1) * Math.cos(z * 0.44 - 0.6)) - 0.24) / 0.30, 0.0, 1.0);
          var sd = hash(x * 2.9, dz * 5.3);
          if (sd > side * patch * (1.0 - dz / 11.0) * 0.62) continue;
          var s2 = hash(sd * 91.7, x);
          var kind = s2 < 0.24 ? 0 : (s2 < 0.48 ? 1 : (s2 < 0.70 ? 2 : (s2 < 0.86 ? 3 : 4)));
          items.at(kind).push({ x: x + (hash(x, sd) - 0.5) * 0.5, z: z + (hash(sd, dz) - 0.5) * 0.5, rot: s2 * 6.283, sc: 0.85 + hash(s2, 3.7) * 0.4, seed: s2 });
        }
      }
      var out = new Array();
      for (k = 0; k < kinds.length; k++) {
        var K = kinds.at(k); var P = new Array(); var N = new Array(); var C = new Array(); var I = new Array(); var b = 0;
        for (b = 0; b < K.n; b++) {
          var a = b / K.n * 6.283 + hash(b, k) * 0.9; var ca = Math.cos(a); var sa = Math.sin(a);
          var h = K.h0 + hash(b * 3.1, k + 2.0) * K.h1; var arch = K.arch * (0.6 + hash(b, k + 5.0) * 0.8); var r0 = 0.05 + hash(b, k + 9.0) * 0.06;
          var base = P.length / 3; var s = 0; var SEG = 6;
          for (s = 0; s <= SEG; s++) {
            var y = -DEPTH + (h + DEPTH) * s / SEG; var up = Math.max(0.0, y / h);
            var off = r0 + Math.pow(up, 2.0) * arch; var w = K.w * (y < 0 ? 0.8 : (1.0 - Math.pow(up, 1.6) * 0.88));
            var mixK = clampNum(-y / DEPTH, 0.0, 1.0); mixK = y < 0 ? 0.45 + 0.55 * mixK : 0.0;
            var e = 0; for (e = -1; e <= 1; e += 2) {
              P.push(ca * off - sa * w * e, y, sa * off + ca * w * e);
              N.push(ca * 0.45 - sa * 0.4 * e, 0.75, sa * 0.45 + ca * 0.4 * e);
              var c3 = 0; for (c3 = 0; c3 < 3; c3++) { var cc = mixNum(K.lo.at(c3), K.hi.at(c3), clampNum(up * 0.9 + hash(b, c3) * 0.05, 0.0, 1.0)); C.push(mixNum(cc, deep.at(c3), mixK)); }
            }
            if (s < SEG) { var q = base + s * 2; I.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); }
          }
          var hasHead = K.head === 'cap' ? b % 2 === 0 : (K.head === 'plume' ? b % 2 === 0 : (K.head !== '' && b % 3 === 0));
          if (hasHead) {
            var y0 = K.head === 'gama' ? h * 0.80 : (K.head === 'plume' ? h * 0.84 : h - 0.02); var len = K.head === 'gama' ? 0.20 : (K.head === 'plume' ? 0.30 : 0.06); var rr = K.head === 'gama' ? 0.026 : (K.head === 'plume' ? 0.030 : (K.head === 'iris' ? 0.050 : 0.018));
            var hx = r0 + Math.pow(y0 / h, 2.0) * arch; var hb = P.length / 3; var ri = 0; var j = 0;
            for (ri = 0; ri < 4; ri++) for (j = 0; j < 6; j++) {
              var prof = ri === 0 ? 0.35 : (ri === 3 ? (K.head === 'plume' ? 0.12 : 0.45) : 1.0); var ja = j / 6 * 6.283;
              P.push(ca * hx + Math.cos(ja) * rr * prof, y0 + len * ri / 3, sa * hx + Math.sin(ja) * rr * prof);
              N.push(Math.cos(ja) * 0.8, 0.5, Math.sin(ja) * 0.8);
              var yel = K.head === 'iris' && ri === 0;
              C.push(yel ? 0.95 : K.hc.at(0), yel ? 0.84 : K.hc.at(1), yel ? 0.25 : K.hc.at(2));
              if (ri < 3) { var j2 = (j + 1) % 6; I.push(hb + ri * 6 + j, hb + ri * 6 + 6 + j, hb + ri * 6 + j2, hb + ri * 6 + j2, hb + ri * 6 + 6 + j, hb + ri * 6 + 6 + j2); }
            }
          }
        }
        var geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); geo.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); geo.setAttribute('color', new THREE.Float32BufferAttribute(C, 3)); geo.setIndex(I);
        var list = items.at(k);
        if (list.length === 0) continue;
        var inst = new THREE.InstancedMesh(geo, mat, list.length);
        var white = new THREE.Color(0xffffff);
        for (i = 0; i < list.length; i++) inst.setColorAt(i, white);
        root.add(inst);
        out.push({ inst: inst, items: list });
      }
      return out;
    },

    seasonAquatic: function(layer, season, lDim) {
      var A = layer.spot5VegCache && layer.spot5VegCache.aquatic; if (!A) return;
      var col = new layer.THREE.Color(); var g = 0; var i = 0;
      for (g = 0; g < A.length; g++) {
        for (i = 0; i < A.at(g).items.length; i++) {
          var t = A.at(g).items.at(i).seed;
          if (season === 2) col.setRGB(2.1 + t * 0.4, 1.05, 0.9); else if (season === 3) col.setRGB(2.0, 1.15, 1.4); else if (season === 0) col.setRGB(1.15, 1.12, 0.9); else col.setRGB(0.9 + t * 0.2, 1.0, 0.95);
          A.at(g).inst.setColorAt(i, col.multiplyScalar(lDim));
        }
        A.at(g).inst.instanceColor.needsUpdate = true;
      }
    },

    updateAquatic: function(layer, env) {
      var A = layer.spot5VegCache && layer.spot5VegCache.aquatic; if (!A) return;
      var d = this.aqDummy || (this.aqDummy = new layer.THREE.Object3D()); var g = 0; var i = 0;
      var wN = clampNum(Math.abs(env.windX) / 16.0, 0.0, 1.0); var sg = env.windX < 0 ? -1 : 1; var t = env.timeSec;
      for (g = 0; g < A.length; g++) {
        for (i = 0; i < A.at(g).items.length; i++) {
          var it = A.at(g).items.at(i);
          var lean = (0.02 + wN * 0.22) * (0.65 + 0.35 * Math.sin(t * (1.2 + wN * 1.7) + it.x * 0.85 + it.z * 0.65));
          d.position.set(it.x, 0.0, -it.z); d.rotation.set(lean * 0.3, it.rot, -lean * sg); d.scale.set(it.sc, it.sc, it.sc); d.updateMatrix();
          A.at(g).inst.setMatrixAt(i, d.matrix);
        }
        A.at(g).inst.instanceMatrix.needsUpdate = true;
      }
    },

    // 遠景樹木の画像化をCPUで行う (GPUの描画先切替・ミップ生成を使わない)
    bakeAtlas: function(THREE, types, px, views) {
      this.tables();
      var W = px * types.length; var H = px * views;
      var out = new Uint8Array(W * H * 4);
      var depth = new Float32Array(W * H).fill(-1e9);
      var lin = this.toLin; var enc = this.toSrgb; var T = this.TS;
      var ti = 0; var vi = 0; var i = 0;
      for (ti = 0; ti < types.length; ti++) {
        var ty = types.at(ti);
        ty.geo.computeBoundingBox();
        var bb = ty.geo.boundingBox; var P = ty.geo.attributes.position.array; var nV = P.length / 3;
        var rad = 0.01;
        for (i = 0; i < nV; i++) rad = Math.max(rad, Math.hypot(P[i * 3], P[i * 3 + 2]));
        ty.w = rad * 2.0 / 0.96;
        ty.h = Math.max(0.01, bb.max.y - bb.min.y) / 0.96;
        ty.midY = (bb.max.y + bb.min.y) * 0.5;
        var ec = new THREE.Color(ty.edge);
        var er = enc[Math.round(ec.r * 4096)]; var eg = enc[Math.round(ec.g * 4096)]; var eb = enc[Math.round(ec.b * 4096)];
        var tex = ty.map ? this.readImage(ty.map.image) : null;
        var ru = ty.map ? ty.map.repeat.x : 1; var rv = ty.map ? ty.map.repeat.y : 1;
        var at = (ty.alphaTest || 0) * 255;
        var C = ty.geo.attributes.color ? ty.geo.attributes.color.array : null;
        var UV = ty.geo.attributes.uv ? ty.geo.attributes.uv.array : null;
        var I = ty.geo.index ? ty.geo.index.array : null;
        var nT = (I ? I.length : nV) / 3;
        var X = new Float32Array(nV); var Y = new Float32Array(nV); var Z = new Float32Array(nV);
        for (vi = 0; vi < views; vi++) {
          var x0c = ti * px; var y0c = (views - 1 - vi) * px;
          var yy = 0; var xx = 0;
          for (yy = y0c; yy < y0c + px; yy++) for (xx = x0c; xx < x0c + px; xx++) { var e0 = (yy * W + xx) * 4; out[e0] = er; out[e0 + 1] = eg; out[e0 + 2] = eb; }
          var ca = Math.cos(0.35 + vi * 1.5708); var sa = Math.sin(0.35 + vi * 1.5708);
          for (i = 0; i < nV; i++) {
            X[i] = x0c + (0.5 + (P[i * 3] * ca + P[i * 3 + 2] * sa) / ty.w) * px;
            Y[i] = y0c + (0.5 - (P[i * 3 + 1] - ty.midY) / ty.h) * px;
            Z[i] = -P[i * 3] * sa + P[i * 3 + 2] * ca;
          }
          for (i = 0; i < nT; i++) {
            var a = I ? I[i * 3] : i * 3; var b = I ? I[i * 3 + 1] : i * 3 + 1; var c = I ? I[i * 3 + 2] : i * 3 + 2;
            var ax = X[a]; var ay = Y[a]; var bx = X[b]; var by = Y[b]; var cx = X[c]; var cy = Y[c];
            var den = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
            if (den > -1e-7 && den < 1e-7) continue;
            var inv = 1 / den;
            var mnx = Math.max(x0c, Math.ceil(Math.min(ax, bx, cx) - 0.5)); var mxx = Math.min(x0c + px - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
            var mny = Math.max(y0c, Math.ceil(Math.min(ay, by, cy) - 0.5)); var mxy = Math.min(y0c + px - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
            for (yy = mny; yy <= mxy; yy++) {
              for (xx = mnx; xx <= mxx; xx++) {
                var qx = xx + 0.5 - ax; var qy = yy + 0.5 - ay;
                var wb = (qx * (cy - ay) - (cx - ax) * qy) * inv; var wc = ((bx - ax) * qy - qx * (by - ay)) * inv; var wa = 1 - wb - wc;
                if (wa < 0 || wb < 0 || wc < 0) continue;
                var di = yy * W + xx; var z = wa * Z[a] + wb * Z[b] + wc * Z[c];
                if (z <= depth[di]) continue;
                var lr = 0.8; var lg = 0.85; var lb = 0.9;
                if (tex && UV) {
                  var uu = (wa * UV[a * 2] + wb * UV[b * 2] + wc * UV[c * 2]) * ru; var vv = (wa * UV[a * 2 + 1] + wb * UV[b * 2 + 1] + wc * UV[c * 2 + 1]) * rv;
                  uu -= Math.floor(uu); vv -= Math.floor(vv);
                  var tI = (Math.min(T - 1, (vv * T) | 0) * T + Math.min(T - 1, (uu * T) | 0)) * 4;
                  if (tex[tI + 3] <= at) continue;
                  lr = lin[tex[tI]]; lg = lin[tex[tI + 1]]; lb = lin[tex[tI + 2]];
                }
                if (C) { lr *= wa * C[a * 3] + wb * C[b * 3] + wc * C[c * 3]; lg *= wa * C[a * 3 + 1] + wb * C[b * 3 + 1] + wc * C[c * 3 + 1]; lb *= wa * C[a * 3 + 2] + wb * C[b * 3 + 2] + wc * C[c * 3 + 2]; }
                depth[di] = z;
                var oi = di * 4;
                out[oi] = enc[Math.min(4096, (lr * 4096) | 0)]; out[oi + 1] = enc[Math.min(4096, (lg * 4096) | 0)]; out[oi + 2] = enc[Math.min(4096, (lb * 4096) | 0)]; out[oi + 3] = 255;
              }
            }
          }
        }
      }
      this.atlasData = { px: out, w: W, h: H };
      var marker = new THREE.Texture();
      marker.name = 'iosAtlas';
      return { rt: { texture: marker }, types: types, views: views };
    },

    // 通常Mesh・PointsはInstancedMeshの代役へ写し、同じ描画経路に統一する
    proxyOf: function(layer, o) {
      var THREE = layer.THREE; var p = o.userData.iosProxy; var i = 0;
      if (!p) {
        if (o.isPoints) {
          var pm = new THREE.MeshBasicMaterial({ color: o.material.color.getHex(), transparent: true, opacity: o.material.opacity, side: THREE.DoubleSide });
          p = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.09, 0.09), pm, o.geometry.attributes.position.count);
        } else {
          p = new THREE.InstancedMesh(o.geometry, o.material, 1);
        }
        o.userData.iosProxy = p;
      }
      p.visible = o.visible;
      if (o.isPoints) {
        var A = o.geometry.attributes.position.array; var d = new THREE.Object3D();
        d.quaternion.copy(layer.camera.quaternion);
        for (i = 0; i < p.count; i++) { d.position.set(A[i * 3], A[i * 3 + 1], A[i * 3 + 2]); d.updateMatrix(); p.setMatrixAt(i, d.matrix); }
      } else {
        p.setMatrixAt(0, o.matrixWorld);
      }
      p.instanceMatrix.needsUpdate = true;
      return p;
    },

    collect: function(layer) {
      var self = this; var solid = new Array(); var clear = new Array(); var groups = new Array(layer.fishGroup, layer.vegGroup, layer.fxGroup); var g = 0;
      layer.scene.updateMatrixWorld();
      var add = function(o) {
        if (!o.isMesh && !o.isPoints) return;
        var it = o.isInstancedMesh ? o : self.proxyOf(layer, o);
        if (it.count < 1) return;
        // SPOT 5は従来の描画順のまま。他マップは半透明を最後に描く
        if (layer.activeSpot !== 5 && it.material.transparent) clear.push(it); else solid.push(it);
      };
      for (g = 0; g < groups.length; g++) groups.at(g).traverse(add);
      return solid.concat(clear);
    },

    writeVerts: function(d, data, off) {
      var at = d.mesh.geometry.attributes; var n = at.position.count; var m = d.mesh.material;
      var P = at.position.array; var N = at.normal ? at.normal.array : null; var U = at.uv ? at.uv.array : null;
      var C = (m.vertexColors && at.color) ? at.color.array : null;
      var ru = (m.map && m.map.name !== 'iosAtlas') ? m.map.repeat.x : 1; var rv = (m.map && m.map.name !== 'iosAtlas') ? m.map.repeat.y : 1;
      var i = 0; var o = off;
      for (i = 0; i < n; i++) {
        data[o] = P[i * 3]; data[o + 1] = P[i * 3 + 1]; data[o + 2] = P[i * 3 + 2];
        data[o + 3] = N ? N[i * 3] : 0; data[o + 4] = N ? N[i * 3 + 1] : 1; data[o + 5] = N ? N[i * 3 + 2] : 0;
        data[o + 6] = U ? U[i * 2] * ru : 0; data[o + 7] = U ? U[i * 2 + 1] * rv : 0;
        data[o + 8] = C ? C[i * 3] : 1; data[o + 9] = C ? C[i * 3 + 1] : 1; data[o + 10] = C ? C[i * 3 + 2] : 1;
        o += 11;
      }
      d.posVer = at.position.version;
    },

    writeInst: function(d) {
      var M = d.mesh.instanceMatrix.array; var C = d.mesh.instanceColor ? d.mesh.instanceColor.array : null;
      var F = this.instData; var i = 0; var o = d.first * 16; var s = 0;
      for (i = 0; i < d.count; i++) {
        F[o] = M[s]; F[o + 1] = M[s + 4]; F[o + 2] = M[s + 8]; F[o + 3] = M[s + 12];
        F[o + 4] = M[s + 1]; F[o + 5] = M[s + 5]; F[o + 6] = M[s + 9]; F[o + 7] = M[s + 13];
        F[o + 8] = M[s + 2]; F[o + 9] = M[s + 6]; F[o + 10] = M[s + 10]; F[o + 11] = M[s + 14];
        F[o + 12] = C ? C[i * 3] : 1; F[o + 13] = C ? C[i * 3 + 1] : 1; F[o + 14] = C ? C[i * 3 + 2] : 1; F[o + 15] = d.mat;
        o += 16; s += 16;
      }
      d.matVer = d.mesh.instanceMatrix.version;
      d.colVer = d.mesh.instanceColor ? d.mesh.instanceColor.version : -1;
      this.dev.queue.writeBuffer(this.inst, d.first * 64, F.buffer, F.byteOffset + d.first * 64, d.count * 64);
    },

    release: function(keepPipe) {
      var names = new Array('vbuf', 'ibuf', 'inst', 'ubuf', 'arrTex', 'atlasTex', 'depthTex'); var i = 0;
      for (i = 0; i < names.length; i++) { var o = this[names.at(i)]; if (o) { try { o.destroy(); } catch (e) {} } this[names.at(i)] = null; }
      this.bind = null; this.key = ''; this.depthKey = ''; this.draws = new Array();
      if (keepPipe) return;
      this.pipe = null; this.pipeBlend = null; this.bgl = null; this.pipeStarted = false; this.dev = null;
    },

    build: function(list) {
      this.release(this.dev === gpu.device);
      var dev = gpu.device; this.dev = dev;
      var layers = new Array(); var i = 0; var vN = 0; var iN = 0; var nI = 0; var seen = new Map();
      for (i = 0; i < list.length; i++) {
        var me = list.at(i); var geo = me.geometry; var cnt = geo.attributes.position.count; var idx = geo.index ? geo.index.count : cnt;
        var map = me.material.map; var lay = -1;
        if (map && map.name !== 'iosAtlas') { lay = layers.indexOf(map); if (lay < 0) { lay = layers.length; layers.push(map); } }
        var same = me.userData.real ? seen.get(geo) : null;
        this.draws.push({ mesh: me, dup: Boolean(same), base: same ? same.base : vN, firstIndex: same ? same.firstIndex : iN, idx: idx, first: nI, count: me.count, mat: i, layer: lay, blend: Boolean(threeLayer.activeSpot !== 5 && me.material.transparent), posVer: 0, matVer: -1, colVer: -1 });
        nI += me.count;
        if (same) continue;
        seen.set(geo, { base: vN, firstIndex: iN });
        vN += cnt; iN += idx;
      }
      var vd = new Float32Array(vN * 11); var id = new Uint32Array(iN); var k = 0;
      for (i = 0; i < this.draws.length; i++) {
        var d = this.draws.at(i);
        if (d.dup) { d.posVer = d.mesh.geometry.attributes.position.version; continue; }
        this.writeVerts(d, vd, d.base * 11);
        var gi = d.mesh.geometry.index;
        var nv = d.mesh.geometry.attributes.position.count; var broken = 0;
        for (k = 0; k < d.idx; k++) { var iv = gi ? gi.array[k] : k; if (!(iv < nv)) { iv = 0; broken++; } id[d.firstIndex + k] = iv; }
        if (broken > 0) iosDiag('部品番号の範囲外 ' + i, broken + ' / ' + d.idx);
      }
      var U = GPUBufferUsage;
      this.vbuf = dev.createBuffer({ label: 'iosVegV', size: vd.byteLength, usage: U.VERTEX | U.COPY_DST });
      this.ibuf = dev.createBuffer({ label: 'iosVegI', size: id.byteLength, usage: U.INDEX | U.COPY_DST });
      this.inst = dev.createBuffer({ label: 'iosVegInst', size: nI * 64, usage: U.STORAGE | U.COPY_DST });
      this.ubuf = dev.createBuffer({ label: 'iosVegU', size: this.uData.byteLength, usage: U.UNIFORM | U.COPY_DST });
      dev.queue.writeBuffer(this.vbuf, 0, vd); dev.queue.writeBuffer(this.ibuf, 0, id);
      this.instData = new Float32Array(nI * 16);
      var tu = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
      this.arrTex = dev.createTexture({ size: { width: this.TS, height: this.TS, depthOrArrayLayers: Math.max(2, layers.length) }, mipLevelCount: 7, format: 'rgba8unorm-srgb', usage: tu });
      for (i = 0; i < layers.length; i++) this.upload(this.arrTex, this.readImage(layers.at(i).image), this.TS, this.TS, i, 7);
      var useAtlas = list.some(function(o) { return o.material.map && o.material.map.name === 'iosAtlas'; });
      var A = (useAtlas && this.atlasData) || { px: new Uint8Array(new Array(255, 255, 255, 255)), w: 1, h: 1 };
      var lv = A.w > 1 ? 6 : 1;
      this.atlasTex = dev.createTexture({ size: { width: A.w, height: A.h }, mipLevelCount: lv, format: 'rgba8unorm-srgb', usage: tu });
      this.upload(this.atlasTex, A.px, A.w, A.h, 0, lv);
      this.sampler = dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' });
      var bgl = this.bgl || dev.createBindGroupLayout({ entries: new Array(
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }
      ) });
      this.bgl = bgl;
      this.bind = dev.createBindGroup({ layout: bgl, entries: new Array(
        { binding: 0, resource: { buffer: this.ubuf } }, { binding: 1, resource: { buffer: this.inst } },
        { binding: 2, resource: this.arrTex.createView({ dimension: '2d-array' }) }, { binding: 3, resource: this.atlasTex.createView() },
        { binding: 4, resource: this.sampler }
      ) });
      if (this.pipeStarted) return;
      this.pipeStarted = true;
      var mod = dev.createShaderModule({ label: 'iosVeg', code: IOS_VEG_WGSL_SRC });
      var self = this;
      var layout = dev.createPipelineLayout({ bindGroupLayouts: new Array(bgl) });
      var make = function(blended) {
        var target = { format: 'rgba8unorm-srgb' };
        // 半透明: 何もない所はPC版と同じ色、既に描かれた不透明物の上には重ねない
        if (blended) target.blend = {
          color: { srcFactor: 'one-minus-dst-alpha', dstFactor: 'one', operation: 'add' },
          alpha: { srcFactor: 'one-minus-dst-alpha', dstFactor: 'one', operation: 'add' }
        };
        return dev.createRenderPipelineAsync({
          layout: layout,
          vertex: { module: mod, entryPoint: 'vs_main', buffers: new Array({ arrayStride: 44, attributes: new Array(
            { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
            { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x3' }) }) },
          fragment: { module: mod, entryPoint: 'fs_main', targets: new Array(target) },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: !blended, depthCompare: 'less' }
        });
      };
      Promise.all(new Array(make(false), make(true))).then(function(ps) {
        if (self.dev === dev) { self.pipe = ps.at(0); self.pipeBlend = ps.at(1); }
      }).catch(function(err) {
        self.failed = true;
        iosDiag('iOS専用描画 pipeline失敗', err);
      });
    },

    drawn: false, probeNext: 0, probeCount: 0, probeBad: 0, probeSpot: -1, probing: false,
    // 植物が実際に写っているかを数回だけ読み戻して確かめる。写っていなければ標準シェーダーへ切り替え、状況を画面に出す
    probe: function(layer) {
      var spot = layer.activeSpot; var now = performance.now(); var self = this; var i = 0; var k = 0;
      if (this.probeSpot !== spot) { this.probeSpot = spot; this.probeCount = 0; this.probeBad = 0; this.probeNext = now + 1200; }
      if (this.probing || this.probeCount >= 6 || now < this.probeNext || !iosReal.handles(spot)) return;
      var F = this.uData; var I = this.instData; var seenTree = 0; var total = 0;
      for (i = 0; i < this.draws.length; i++) {
        var d = this.draws.at(i); if (!d.mesh.userData.real || d.mesh.userData.real.kind !== 2) continue;
        for (k = 0; k < d.count; k++) {
          var o = (d.first + k) * 16; var x = I[o + 3]; var y = I[o + 7] + 5.0; var z = I[o + 11]; total++;
          var w = F[3] * x + F[7] * y + F[11] * z + F[15]; if (w < 1.0) continue;
          if (Math.abs(F[0] * x + F[4] * y + F[8] * z + F[12]) < w && Math.abs(F[1] * x + F[5] * y + F[9] * z + F[13]) < w) seenTree++;
        }
      }
      if (seenTree < 5) return;
      this.probing = true; var dev = this.dev; var W = gpu.thW; var H = gpu.thH; var bpr = Math.ceil(W * 4 / 256) * 256; var ROWS = 14;
      try {
        var buf = dev.createBuffer({ label: 'iosVegProbe', size: bpr * ROWS, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        var enc = dev.createCommandEncoder({ label: 'iosVegProbe' });
        for (i = 0; i < ROWS; i++) enc.copyTextureToBuffer({ texture: gpu.threeTex, origin: { x: 0, y: Math.floor(H * (0.12 + 0.70 * i / ROWS)), z: 0 } }, { buffer: buf, offset: bpr * i, bytesPerRow: bpr, rowsPerImage: 1 }, { width: W, height: 1, depthOrArrayLayers: 1 });
        dev.queue.submit(new Array(enc.finish()));
        buf.mapAsync(GPUMapMode.READ).then(function() {
          var a = new Uint8Array(buf.getMappedRange()); var hit = 0; var r = 0; var c = 0;
          for (r = 0; r < ROWS; r++) for (c = 0; c < W; c++) if (a[r * bpr + c * 4 + 3] > 215) hit++;
          buf.unmap(); buf.destroy(); self.probing = false;
          if (self.dev !== dev || layer.activeSpot !== spot) return;
          self.judge(spot, hit / (W * ROWS), seenTree, total);
        }).catch(function() { self.probing = false; self.probeCount = 99; });
      } catch (e) { this.probing = false; this.probeCount = 99; }
    },
    judge: function(spot, ratio, seenTree, total) {
      this.probeCount++; var now = performance.now();
      if (ratio > 0.004) { this.probeBad = 0; this.probeNext = now + (this.probeCount < 3 ? 2500 : 12000); return; }
      this.probeBad++; this.probeNext = now + 400;
      if (this.probeBad < 2) return;
      this.probeBad = 0; this.probeNext = now + 1500;
      var st = '画面内の木 ' + seenTree + '/' + total + '本 / 写った割合 ' + (ratio * 100).toFixed(2) + '% / 描画数 ' + this.draws.length + ' / 画質 ' + iosQ.get().name + ' / ' + gpu.thW + 'x' + gpu.thH;
      if (!iosReal.failed) { iosReal.failed = true; iosDiag('写実描画で植物が写らないため標準描画へ切替 SPOT ' + spot, st); }
      else { this.probeCount = 99; iosDiag('標準描画でも植物が写りません SPOT ' + spot, st); }
    },
    draw: function(layer, camera) {
      this.drawn = false;
      if (this.failed || !gpu.device || !gpu.threeView) return;
      var list = this.collect(layer);
      if (list.length === 0 || list.length > 64) return;
      var key = list.map(function(o) { return o.id + ':' + o.count; }).join(',');
      if (this.dev !== gpu.device || this.key !== key) { this.build(list); this.key = key; }
      if (!this.pipe) return;
      var realOn = iosReal.ready(this.draws);
      if (realOn === false) return;
      var dev = this.dev; var q = dev.queue; var i = 0;
      for (i = 0; i < this.draws.length; i++) {
        var d = this.draws.at(i); var me = d.mesh;
        if (!me.visible) continue;
        if (me.geometry.attributes.position.version !== d.posVer) {
          var tmp = new Float32Array(me.geometry.attributes.position.count * 11);
          this.writeVerts(d, tmp, 0);
          q.writeBuffer(this.vbuf, d.base * 44, tmp);
        }
        if (me.instanceMatrix.version !== d.matVer || (me.instanceColor && me.instanceColor.version !== d.colVer)) this.writeInst(d);
      }
      camera.updateMatrixWorld();
      var F = this.uData;
      var P = camera.projectionMatrix.elements; var V = camera.matrixWorldInverse.elements; var r = 0; var c = 0;
      for (c = 0; c < 4; c++) for (r = 0; r < 4; r++) F[c * 4 + r] = P[r] * V[c * 4] + P[4 + r] * V[c * 4 + 1] + P[8 + r] * V[c * 4 + 2] + P[12 + r] * V[c * 4 + 3];
      var put = function(o, a, b, cc, w) { F[o] = a; F[o + 1] = b; F[o + 2] = cc; F[o + 3] = w; };
      var sun = layer.sunLight; var hm = layer.hemiLight; var tg = sun.target ? sun.target.position : { x: 0, y: 0, z: 0 };
      var lx = sun.position.x - tg.x; var ly = sun.position.y - tg.y; var lz = sun.position.z - tg.z; var ll = Math.hypot(lx, ly, lz) || 1;
      put(16, camera.position.x, camera.position.y, camera.position.z, 1);
      put(20, lx / ll, ly / ll, lz / ll, layer.activeSpot === 5 ? 0 : 1);
      put(24, sun.color.r * sun.intensity, sun.color.g * sun.intensity, sun.color.b * sun.intensity, 0);
      put(28, hm.color.r * hm.intensity, hm.color.g * hm.intensity, hm.color.b * hm.intensity, 0);
      put(32, hm.groundColor.r * hm.intensity, hm.groundColor.g * hm.intensity, hm.groundColor.b * hm.intensity, 0);
      var fg = layer.scene.fog;
      put(36, fg.color.r, fg.color.g, fg.color.b, fg.density);
      for (i = 0; i < this.draws.length; i++) {
        var dm = this.draws.at(i); var m = dm.mesh.material; var o = 40 + dm.mat * 12; var ei = m.emissiveIntensity || 0;
        var isFish = m.map === layer.fishTex || (m.map && layer.fishTex && m.map.image === layer.fishTex.image) || Boolean(dm.mesh.userData.soft);
        put(o, m.color.r, m.color.g, m.color.b, m.colorWrite === false ? 0 : (m.transparent ? m.opacity : 1));
        put(o + 4, m.emissive ? m.emissive.r * ei : 0, m.emissive ? m.emissive.g * ei : 0, m.emissive ? m.emissive.b * ei : 0, isFish ? 0.02 : (m.alphaTest || 0) - 0.001);
        put(o + 8, dm.layer, (m.map && m.map.name === 'iosAtlas') ? 1 : 0, m.isMeshBasicMaterial ? 1 : 0, isFish ? 1 : 0);
      }
      q.writeBuffer(this.ubuf, 0, F);
      var dk = gpu.thW + 'x' + gpu.thH;
      if (this.depthKey !== dk) {
        if (this.depthTex) this.depthTex.destroy();
        this.depthTex = dev.createTexture({ size: { width: gpu.thW, height: gpu.thH }, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this.depthKey = dk;
      }
      if (realOn) iosReal.write(layer, camera, this.draws);
      var enc = dev.createCommandEncoder({ label: 'iosVeg' });
      if (realOn) iosReal.shadowPass(enc, layer, this.draws);
      var pass = enc.beginRenderPass({
        colorAttachments: new Array({ view: gpu.threeView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }),
        depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' }
      });
      var mode = 0;
      pass.setPipeline(this.pipe); pass.setBindGroup(0, this.bind); pass.setVertexBuffer(0, this.vbuf); pass.setIndexBuffer(this.ibuf, 'uint32');
      for (i = 0; i < this.draws.length; i++) {
        var dd = this.draws.at(i);
        if (!dd.mesh.visible) continue;
        var want = (realOn && dd.mesh.userData.real) ? 2 : (dd.blend ? 1 : 0);
        if (want !== mode) {
          mode = want;
          pass.setPipeline(mode === 2 ? iosReal.pipe : (mode === 1 ? this.pipeBlend : this.pipe));
          pass.setBindGroup(0, mode === 2 ? iosReal.bind0 : this.bind);
          if (mode === 2) pass.setBindGroup(1, iosReal.bind1);
        }
        pass.drawIndexed(mode === 2 ? iosReal.leafCount(dd, layer.activeSpot) : dd.idx, dd.count, dd.firstIndex, dd.base, dd.first);
      }
      pass.end();
      q.submit(new Array(enc.finish()));
      this.drawn = true;
      this.probe(layer);
    }
  };

  /* ==========================================================================
   * 8-B2. iOS系専用 写実植生 (SPOT 4 深淵水道 / SPOT 8 深淵急流)
   *       原本の配置・樹種・四季色を立体のまま描き、葉の透過光・樹皮の凹凸・
   *       木どうしと地面への影・雪の積もりを加える。PC/Androidと他SPOTは不使用。
   * ========================================================================== */
  var IOS_REAL_WGSL_SRC =
    'struct Mat { color: vec4<f32>, emis: vec4<f32>, prm: vec4<f32> };' +
    'struct Frame { vp: mat4x4<f32>, lvp: mat4x4<f32>, cam: vec4<f32>, sunDir: vec4<f32>, sunCol: vec4<f32>, hemiS: vec4<f32>, hemiG: vec4<f32>, fog: vec4<f32>, wind: vec4<f32>, crv: vec4<f32>, gust: vec4<f32>, mats: array<Mat, 64> };' +
    'struct Inst { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, col: vec4<f32> };' +
    '@group(0) @binding(0) var<uniform> f: Frame;' +
    '@group(0) @binding(1) var<storage, read> insts: array<Inst>;' +
    '@group(0) @binding(2) var t_arr: texture_2d_array<f32>;' +
    '@group(0) @binding(3) var s_tex: sampler;' +
    '@group(1) @binding(0) var t_shadow: texture_depth_2d;' +
    '@group(1) @binding(1) var s_cmp: sampler_comparison;' +
    'struct VOut { @builtin(position) pos: vec4<f32>, @location(0) nrm: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) col: vec3<f32>, @location(3) wpos: vec3<f32>, @location(4) @interpolate(flat) mi: u32, @location(5) rest: vec3<f32> };' +
    'struct SOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) mi: u32 };' +
    '@vertex fn vs_main(@builtin(instance_index) ii: u32, @location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) vc: vec3<f32>) -> VOut {' +
      'let q = insts[ii]; let p4 = vec4<f32>(p, 1.0); let mi = min(u32(q.col.w + 0.5), 63u); let m = f.mats[mi];' +
      'var w = vec3<f32>(dot(q.r0, p4), dot(q.r1, p4), dot(q.r2, p4));' +
      'let rest = w; let t = f.cam.w;' +
      'if (m.emis.x > 0.5) {' + // 風: 幹の根元は動かさず、上ほど大きくしなる (幹と樹冠は同じ量)
        'let H = length(vec3<f32>(q.r0.y, q.r1.y, q.r2.y)) * m.emis.y; let u = clamp((w.y - q.r1.w) / max(H, 0.01) + m.emis.z, 0.0, 1.2);' +
        'let sd = q.r0.w * 1.7 + q.r2.w * 2.3; let g = 0.62 + 0.38 * sin(t * (0.72 + f.gust.x * 0.45) + sd * 1.35);' +
        'let push = (f.gust.y * f.gust.x * 0.65 * g + sin(t * 0.65 + sd) * 0.18) * 1.65 * u * sqrt(u);' +
        'w = w + vec3<f32>(push, -abs(push) * 0.06, push * 0.22);' +
      '}' +
      'let ph = w.x * 0.9 + w.z * 1.3 + q.r0.w * 2.1;' +
      'let amp = m.prm.z * f.wind.x * select(1.0, clamp(p.y, 0.0, 1.0), m.prm.y > 2.5);' + // 葉先のそよぎ (草花は根元を固定)
      'w = w + vec3<f32>(sin(t * 3.1 + ph * 2.0), 0.5 * sin(t * 4.3 + ph * 1.7), cos(t * 2.7 + ph)) * amp;' +
      'let s2 = max(q.r0.xyz * q.r0.xyz + q.r1.xyz * q.r1.xyz + q.r2.xyz * q.r2.xyz, vec3<f32>(0.00000001));' +
      'let nn = n / s2;' +
      'var o: VOut; o.pos = f.vp * vec4<f32>(w, 1.0);' +
      'o.nrm = vec3<f32>(dot(q.r0.xyz, nn), dot(q.r1.xyz, nn), dot(q.r2.xyz, nn));' +
      'o.uv = uv; o.col = vc * q.col.rgb; o.wpos = w; o.mi = mi; o.rest = rest; return o;' +
    '}' +
    '@vertex fn vs_shadow(@builtin(instance_index) ii: u32, @location(0) p: vec3<f32>, @location(2) uv: vec2<f32>) -> SOut {' +
      'let q = insts[ii]; let p4 = vec4<f32>(p, 1.0);' +
      'let w = vec3<f32>(dot(q.r0, p4), dot(q.r1, p4), dot(q.r2, p4));' +
      'var o: SOut; o.pos = f.lvp * vec4<f32>(w, 1.0); o.uv = uv; o.mi = min(u32(q.col.w + 0.5), 63u); return o;' +
    '}' +
    '@fragment fn fs_shadow(i: SOut) {' +
      'let m = f.mats[i.mi];' +
      'let a = textureSample(t_arr, s_tex, i.uv, i32(max(m.prm.x, 0.0))).a;' +
      'if (m.prm.x > -0.5 && a <= m.emis.w) { discard; }' +
    '}' +
    'fn sunVis(w: vec3<f32>, bias: f32) -> f32 {' +
      'let c = f.lvp * vec4<f32>(w, 1.0); let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);' +
      'if (uv.x < 0.003 || uv.x > 0.997 || uv.y < 0.003 || uv.y > 0.997 || c.z > 0.999) { return 1.0; }' +
      'let z = c.z - bias * f.sunDir.w; let e = f.crv.y;' +
      'let a = textureSampleCompareLevel(t_shadow, s_cmp, uv + vec2<f32>(-0.6, -1.4) * e, z) + textureSampleCompareLevel(t_shadow, s_cmp, uv + vec2<f32>(1.4, -0.6) * e, z);' +
      'let b = textureSampleCompareLevel(t_shadow, s_cmp, uv + vec2<f32>(0.6, 1.4) * e, z) + textureSampleCompareLevel(t_shadow, s_cmp, uv + vec2<f32>(-1.4, 0.6) * e, z);' +
      'return (a + b) * 0.25;' +
    '}' +
    'fn mottle(w: vec3<f32>) -> f32 { return 0.5 + 0.5 * sin(w.x * 1.7 + 1.3 * sin(w.z * 1.1 + w.y * 0.7)) * sin(w.y * 1.9 + 1.1 * sin(w.x * 1.3)); }' +
    'fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.30, 0.59, 0.11)); }' +
    '@fragment fn fs_main(i: VOut) -> @location(0) vec4<f32> {' +
      'let dx = dpdx(i.uv); let dy = dpdy(i.uv);' +
      'let px = dpdx(i.wpos); let py = dpdy(i.wpos);' +
      'let m = f.mats[i.mi]; let kind = m.prm.y; let lay = i32(max(m.prm.x, 0.0));' +
      'let t = textureSample(t_arr, s_tex, i.uv, lay);' +
      'let v = f.cam.xyz - i.wpos; let dist = max(length(v), 0.001); let vd = v / dist;' +
      'let day = f.wind.y;' +
      'if (kind > 3.5) {' + // 見えない地形・岩: 奥行きと木の影だけを背景へ重ねる
        'let above = smoothstep(0.02, 0.30, i.wpos.y - f.wind.z);' +
        'if (above <= 0.0) { return vec4<f32>(0.0); }' +
        'return vec4<f32>(0.0, 0.0, 0.0, (1.0 - sunVis(i.wpos, 0.18)) * day * above * exp(-dist * 0.010));' +
      '}' +
      'let lod = max(0.0, 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)) * 262144.0, 0.000001)));' +
      'if (kind != 2.0 && t.a * (1.0 + lod * 0.24) <= m.emis.w) { discard; }' + // 遠くでも葉が痩せない補正
      'var alb = t.rgb * i.col * m.color.rgb * (0.86 + 0.28 * mottle(i.wpos * 0.6));' +
      'var n = normalize(i.nrm + vec3<f32>(0.0, 0.00001, 0.0));' +
      'let l = f.sunDir.xyz; let snow = f.hemiG.w;' +
      'let hs = f.hemiS.rgb + vec3<f32>(0.75, 1.32, 2.14) * f.hemiS.w; let hg = f.hemiG.rgb + vec3<f32>(0.047, 0.126, 0.025) * f.hemiS.w;' +
      'var c = vec3<f32>(0.0);' +
      'if (kind == 2.0) {' + // 樹皮: 縦割れの凹凸・日陰側の苔・枝上の雪
        'let h0 = lum(t.rgb);' +
        'let hx = (lum(textureSampleLevel(t_arr, s_tex, i.uv + dx, lay, lod).rgb) - h0) * 0.10; let hy = (lum(textureSampleLevel(t_arr, s_tex, i.uv + dy, lay, lod).rgb) - h0) * 0.10;' +
        'let r1 = cross(py, n); let r2 = cross(n, px); let det = dot(px, r1);' +
        'let g = (r1 * hx + r2 * hy) * sign(det);' +
        'let nb = abs(det) * n - g; n = select(n, normalize(nb), dot(nb, nb) > 0.0000000001);' +
        'let shade = clamp(0.35 - 0.65 * dot(n.xz, l.xz), 0.0, 1.0);' +
        'let mossK = f.crv.z * shade * smoothstep(0.35, 0.80, mottle(i.wpos * 2.3 + vec3<f32>(3.1, 0.0, 1.7)));' +
        'alb = mix(alb, vec3<f32>(0.045, 0.085, 0.018) * (0.5 + 3.0 * h0) * lum(i.col) * 2.2, mossK);' +
        'alb = mix(alb, vec3<f32>(0.78, 0.83, 0.92) * (0.35 + 0.65 * f.crv.w), snow * smoothstep(0.30, 0.70, n.y + (h0 - 0.1) * 0.8));' +
        'let sh = sunVis(i.rest + n * 0.05, 0.14); let nl = max(dot(n, l), 0.0);' +
        'let hv = normalize(vd + l); let spec = pow(max(dot(n, hv), 0.0), mix(14.0, 48.0, f.sunCol.w)) * mix(0.02, 0.22, f.sunCol.w) * nl;' +
        'c = (alb * (f.sunCol.rgb * nl * sh * 1.30 + mix(hg, hs, 0.5 + 0.5 * n.y)) + f.sunCol.rgb * spec * sh) * 0.3183099;' +
      '} else {' + // 葉: 回り込む光・逆光の透け・表面のつや
        'let flat_n = normalize(cross(px, py)); let bend = select(-flat_n, flat_n, dot(flat_n, n) > 0.0);' +
        'n = normalize(n * 0.78 + bend * 0.30);' +
        'alb = mix(alb, lum(alb) * vec3<f32>(1.04, 1.02, 0.80), 0.24);' + // 原色すぎる緑を自然な葉色へ
        'let cover = 0.92 * snow * m.prm.w * smoothstep(0.34, 0.78, n.y * 0.72 + (mottle(i.rest * 3.7) - 0.5) * 0.62 + (mottle(i.rest.zxy * 1.1) - 0.5) * 0.34 + (lum(t.rgb) - 0.14) * 1.1 + f.gust.w);' +
        'alb = mix(alb, vec3<f32>(0.80, 0.85, 0.94) * (0.35 + 0.65 * f.crv.w), cover);' +
        'var sh = 0.80; if (f.gust.z < 1.3) { sh = mix(0.34, 1.0, sunVis(i.rest + l * 0.10, 0.34)); }' +
        'let nd = dot(n, l); let wrap = clamp((nd + 0.38) / 1.38, 0.0, 1.0);' +
        'let through = (0.30 * clamp(-nd + 0.15, 0.0, 1.0) + 0.95 * pow(clamp(dot(-vd, l), 0.0, 1.0), 4.0)) * m.color.w * (1.0 - cover);' +
        'let hv = normalize(vd + l); let fres = 0.04 + 0.30 * pow(1.0 - clamp(dot(vd, hv), 0.0, 1.0), 5.0);' +
        'let spec = pow(max(dot(n, hv), 0.0), mix(18.0, 70.0, f.sunCol.w)) * fres * mix(1.1, 4.2, f.sunCol.w) * max(nd, 0.0);' +
        'let am0 = mix(hg, hs, 0.5 + 0.5 * n.y); let amb = mix(am0, vec3<f32>(lum(am0)) * vec3<f32>(0.97, 1.0, 1.08), cover * 0.72) * f.gust.z;' + // 雪が空色に染まりすぎないようにする
        'c = (alb * (f.sunCol.rgb * wrap * wrap * sh * 1.35 + amb) + alb * vec3<f32>(1.35, 1.20, 0.45) * f.sunCol.rgb * through * sh + f.sunCol.rgb * spec * sh * lum(i.col) * 1.6) * 0.3183099;' +
      '}' +
      'let fogK = 1.0 - exp(-f.fog.w * f.fog.w * dist * dist);' +
      'c = mix(max(c, vec3<f32>(0.000001)), f.fog.rgb, clamp(fogK, 0.0, 1.0));' +
      // 原本の合成カーブを、この版の合成式 (pow 0.92 x 1.28) に合わせて逆算して書き込む
      'let tg = f.wind.w * pow(max(c, vec3<f32>(0.000001)), vec3<f32>(f.crv.x));' +
      'let ts = select(tg, vec3<f32>(0.90) + 0.38 * (vec3<f32>(1.0) - exp((vec3<f32>(0.90) - tg) / 0.38)), tg > vec3<f32>(0.90));' +
      'return vec4<f32>(clamp(pow(max(ts, vec3<f32>(0.000001)) / 1.28, vec3<f32>(1.0869565)), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);' +
    '}';

  var iosReal = {
    TS: 512, SM: 2048,
    nk: 0.00048828125, // 模様の細かさ (SPOT 8 の岩だけ 2倍)
    dev: null, bgl0: null, bgl1: null, pipe: null, pipeShadow: null, pipeStarted: false, failed: false,
    ubuf: null, texArr: null, shadowTex: null, bind0: null, bind1: null, buildKey: '', shadowKey: '',
    uData: new Float32Array(68 + 64 * 12), sets: {}, waitStart: {}, tex: {},

    handles: function(spot) { return spot === 4 || spot === 8; },
    // PC (Three.js描画) で原本の木を表示中か
    nativeOn: function(spot) { var s = this.sets[spot]; return !gpu.ownVeg && Boolean(s && s.state === 'ready' && threeLayer.activeSpot === spot); },

    // 入場時のロード画面を、植物が描けるまで維持するかどうか (最大12秒)
    waiting: function(spot) {
      if (!this.handles(spot) || iosVeg.failed) return false;
      var st = this.sets[spot];
      if (st && (st.state === 'failed' || (st.state === 'ready' && (st.shown || (this.failed && gpu.threeHasValidTex))))) return false;
      if (!this.waitStart[spot]) this.waitStart[spot] = performance.now();
      return performance.now() - this.waitStart[spot] < 12000;
    },

    release: function(keepPipe) {
      var names = new Array('ubuf', 'texArr', 'shadowTex'); var i = 0;
      for (i = 0; i < names.length; i++) { var o = this[names.at(i)]; if (o) { try { o.destroy(); } catch (e) {} } this[names.at(i)] = null; }
      this.bind0 = null; this.bind1 = null; this.buildKey = ''; this.shadowKey = '';
      if (keepPipe) return;
      this.pipe = null; this.pipeShadow = null; this.bgl0 = null; this.bgl1 = null; this.pipeStarted = false; this.dev = null;
    },

    fr: function(v) { return v - Math.floor(v); },
    hash: function(x, y) { var v = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123; return v - Math.floor(v); },
    ss: function(a, b, x) { var t = clampNum((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); },

    // 背景シェーダーの noise / fbm / ridgedFbm と同じ値を返す (1024pxノイズを線形補間)
    noise: function(x, y, ch) {
      var b = bakeMgr.getNoiseBytes(); var u = (x + 0.5) * this.nk * NOISE_SIZE - 0.5; var v = (y + 0.5) * this.nk * NOISE_SIZE - 0.5;
      var x0 = Math.floor(u); var y0 = Math.floor(v); var fx = u - x0; var fy = v - y0; var M = NOISE_SIZE - 1;
      var g = function(ix, iy) { return b[(((iy & M) * NOISE_SIZE) + (ix & M)) * 4 + ch]; };
      return mixNum(mixNum(g(x0, y0), g(x0 + 1, y0), fx), mixNum(g(x0, y0 + 1), g(x0 + 1, y0 + 1), fx), fy) / 255.0;
    },
    fbm: function(x, y) {
      var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
      return 0.5 * this.noise(x, y, 0) + 0.25 * this.noise(x2, y2, 0) + 0.125 * this.noise(x, y, 1) + 0.0625 * this.noise(1.6 * x2 - 1.2 * y2, 1.2 * x2 + 1.6 * y2, 0);
    },
    ridged: function(x, y) {
      var r = function(v) { var k = 1.0 - Math.abs(v * 2.0 - 1.0); return k * k; };
      var x2 = 1.6 * x - 1.2 * y; var y2 = 1.2 * x + 1.6 * y;
      return 0.48 * r(this.noise(x, y, 0)) + 0.26 * r(this.noise(x2 * 1.1, y2 * 1.1, 0)) + 0.16 * r(this.noise(x, y, 1)) + 0.10 * r(this.noise((1.6 * x2 - 1.2 * y2) * 1.15, (1.2 * x2 + 1.6 * y2) * 1.15, 0));
    },
    // SPOT 4 のガケの高さ (背景シェーダー getCapeGroundY と同式。模様は原本と同じ2048px)
    n2k: function(x, y, g) {
      var x0 = Math.floor(x); var y0 = Math.floor(y); var fx = x - x0; var fy = y - y0;
      var at = function(i, j) { i &= 2047; j &= 2047; return fastHash8(g ? (i + 731) & 2047 : i, g ? (j + 1297) & 2047 : j) / 255.0; };
      return mixNum(mixNum(at(x0, y0), at(x0 + 1, y0), fx), mixNum(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx), fy);
    },
    groundY4: function(x, z) {
      var n = this.n2k; var fb = function(a, b) { var c = 1.6 * a - 1.2 * b; var d = 1.2 * a + 1.6 * b; return 0.5 * n(a, b) + 0.25 * n(c, d) + 0.125 * n(a, b, 1) + 0.0625 * n(1.6 * c - 1.2 * d, 1.2 * c + 1.6 * d); };
      var sq = function(v) { var k = 1.0 - Math.abs(v * 2.0 - 1.0); return k * k; };
      var rg = function(a, b) { var c = 1.6 * a - 1.2 * b; var d = 1.2 * a + 1.6 * b; return 0.48 * sq(n(a, b)) + 0.26 * sq(n(c * 1.1, d * 1.1)) + 0.16 * sq(n(a, b, 1)) + 0.10 * sq(n((1.6 * c - 1.2 * d) * 1.15, (1.2 * c + 1.6 * d) * 1.15)); };
      var cape = -6.6 - (z - 34.0) * 0.36 + Math.sin(z * 0.14) * 2.1;
      var edge = 29.5 + (x + 13.0) * 0.72 + Math.sin(x * 0.35) * 2.4 + fb(x * 0.16, z * 0.16) * 4.2;
      var fade = this.ss(edge - 10.5, edge + 7.5, z) * this.ss(158.0, 96.0, z);
      var ridge = fb(x * 0.09 + 1.4, z * 0.09 + 2.8) * 6.5;
      var j1 = rg(x * 0.52 + 3.1, z * 0.52 + 1.7); var j2 = rg(x * 1.25 - 1.9, z * 1.25 - 4.2);
      var shelf = Math.floor((ridge + j1 * 1.45) * 1.15) * 0.36;
      return mixNum(-12.0, (ridge * 0.68 + (j1 * 1.85 + j2 * 0.85) * 0.62 + shelf) - (x - cape) * 0.76 - 0.55, fade);
    },
    // 原本が木を置くときに使う簡易式 (getCapeGroundYJS)
    plantY4: function(x, z) {
      var cape = -6.6 - (z - 34.0) * 0.36 + Math.sin(z * 0.14) * 2.1; var ne = 0.5 + 0.25 * Math.sin(x * 0.16) * Math.cos(z * 0.16);
      var edge = 29.5 + (x + 13.0) * 0.72 + Math.sin(x * 0.35) * 2.4 + ne * 4.2; var fade = this.ss(edge - 10.5, edge + 7.5, z) * this.ss(126.0, 74.0, z);
      var ridge = (0.5 + 0.25 * Math.sin(x * 0.09 + 1.4) * Math.cos(z * 0.09 + 2.8)) * 6.5; var j1 = 0.55 + 0.25 * Math.cos(x * 0.55 + 3.1) * Math.sin(z * 0.55 + 1.7);
      return -12.0 * (1.0 - fade) + ((ridge * 0.68 + j1 * 1.885 + Math.floor((ridge + j1 * 1.6) * 1.15) * 0.38) - (x - cape) * 0.76 - 0.55) * fade;
    },
    // SPOT 8 の地面の高さ (背景シェーダーが読むベイク画像をそのまま参照)
    groundY8: function(x, z) {
      var b = bakeMgr.getSpotBakeBytes(8); var N = BAKE_SIZE;
      var u = clampNum(0.5 + 0.5 * x / (30.0 + 0.8 * Math.abs(x)), 0.001, 0.999) * N - 0.5; var v = clampNum(Math.sqrt(clampNum((z + 10.0) / 180.0, 0.0, 1.0)), 0.001, 0.999) * N - 0.5;
      var x0 = Math.floor(u); var y0 = Math.floor(v); var fx = u - x0; var fy = v - y0;
      var g = function(ix, iy) { var o = (clampNum(iy, 0, N - 1) * N + clampNum(ix, 0, N - 1)) * 4; return b[o] * 256 + b[o + 1]; };
      return mixNum(mixNum(g(x0, y0), g(x0 + 1, y0), fx), mixNum(g(x0, y0 + 1), g(x0 + 1, y0 + 1), fx), fy) / 65535.0 * 40.0 - 6.0;
    },
    centerX8: function(z) {
      var b = (z - 21.5) * 0.095;
      return -1.2 - this.ss(16.0, 5.5, z) * 11.5 + Math.exp(-b * b) * 5.6 - this.ss(26.0, 54.0, z) * 0.8 + Math.sin(z * 0.08) * 0.85;
    },

    // 枝葉テクスチャ 512px。kind 0:杉・檜・樅 (原本SPOT 8) / 1:松 (原本SPOT 4) / 2:広葉樹 (原本SPOT 8)
    leafTex: function(THREE, kind) {
      var px = gpu.ownVeg ? 512 : 1024; // PCは高解像度
      var c = document.createElement('canvas'); c.width = px; c.height = px;
      var g = c.getContext('2d'); g.clearRect(0, 0, px, px); g.scale(px / 512, px / 512);
      var rnd = function(a, b) { var v = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return v - Math.floor(v); };
      var twigs = new Array(); var steps = kind === 2 ? 7 : 8;
      var grow = function(x0, y0, ang, len, wid, depth) {
        var px = x0; var py = y0; var bend = (rnd(depth * 17, ang * 5.0) - 0.5) * 0.08; var s = 1;
        for (s = 1; s <= steps; s++) {
          var u = s / steps; var a = ang + bend * u; var nx = px + Math.cos(a) * (len / steps); var ny = py + Math.sin(a) * (len / steps);
          g.strokeStyle = depth < 2 ? '#3a2314' : '#4a3120'; g.lineWidth = Math.max(kind === 2 ? 1.0 : 1.5, wid * (1.0 - u * 0.48)); g.lineCap = 'round';
          g.beginPath(); g.moveTo(px, py); g.lineTo(nx, ny); g.stroke();
          if (depth >= 1 && s >= 2) twigs.push({ x: nx, y: ny, a: a, d: depth });
          if (depth < 4 && s >= 2 && s % 2 === 1) grow(nx, ny, a + ((s + depth) % 2 === 0 ? 1 : -1) * (0.46 + rnd(s, depth) * 0.22), len * (0.62 - depth * 0.06), wid * 0.56, depth + 1);
          px = nx; py = ny;
        }
      };
      grow(256, 495, -Math.PI * 0.5 + 0.03, 380, 5, 0); grow(256, 435, -Math.PI * 0.5 - 0.56, 248, 3.2, 1); grow(256, 420, -Math.PI * 0.5 + 0.58, 242, 3.2, 1);
      var ti = 0; var k = 0; var tw = null; var side = 1; var r1 = 0; var r2 = 0; var r3 = 0; var lay = 0;
      if (kind === 0) {
        for (lay = 0; lay < 2; lay++) for (ti = 0; ti < twigs.length; ti++) for (k = 0; k < (lay === 0 ? 10 : 12); k++) {
          tw = twigs.at(ti); side = k % 2 === 0 ? 1 : -1;
          r1 = rnd(ti * 19 + k + lay * 31, 1.7); r2 = rnd(ti * 23 + k, 5.3 + lay); r3 = rnd(k * 7 + lay, ti * 13);
          var na = tw.a + side * (0.24 + r1 * 0.85) + (r2 - 0.5) * 0.25 + Math.PI * 0.5; var al = (r2 - 0.25) * (lay === 0 ? 7.0 : 4.2);
          var nL = (11.5 + r2 * 8.5) * (lay === 0 ? 1.15 : 0.92); var nW = lay === 0 ? 3.2 : 2.35;
          var grn = Math.min(255, Math.floor((96 + r1 * 86) * (0.68 + tw.d * 0.08 + r3 * 0.24) * (lay === 0 ? 0.48 : 1.04)));
          g.save(); g.translate(tw.x + Math.cos(na - Math.PI * 0.5) * al + (rnd(k, ti + lay * 7) - 0.5) * 3.2, tw.y + Math.sin(na - Math.PI * 0.5) * al + (rnd(ti, k + lay * 11) - 0.5) * 3.2); g.rotate(na);
          g.fillStyle = 'rgb(' + Math.floor(grn * (lay === 1 ? 0.78 : 0.56 + r3 * 0.14)) + ',' + grn + ',' + Math.floor(grn * (lay === 0 ? 0.68 : 0.48 + r1 * 0.10)) + ')';
          g.beginPath(); g.moveTo(0, 0); g.lineTo(nW, -nL * 0.58); g.lineTo(0, -nL); g.lineTo(-nW, -nL * 0.58); g.closePath(); g.fill(); g.restore();
        }
      } else if (kind === 1) {
        for (ti = 0; ti < twigs.length; ti++) for (k = 0; k < 26; k++) {
          tw = twigs.at(ti); side = k % 2 === 0 ? 1 : -1; r1 = rnd(ti * 19 + k, 1.7); r2 = rnd(ti * 23 + k, 5.3);
          var pL = 11 + r2 * 8.5; var sh = 104 + Math.floor(r1 * 104 + tw.d * 12);
          g.save(); g.translate(tw.x + (rnd(k, ti) - 0.5) * 5.5, tw.y + (rnd(ti, k) - 0.5) * 5.5); g.rotate(tw.a + side * (0.16 + r1 * 1.18) + (r2 - 0.5) * 0.24 + Math.PI * 0.5);
          g.fillStyle = 'rgb(' + Math.floor(sh * 0.85) + ',' + sh + ',' + Math.floor(sh * 0.80) + ')';
          g.beginPath(); g.moveTo(-0.6, 0); g.lineTo(1.0, -pL * 0.80); g.lineTo(0, -pL); g.lineTo(-1.0, -pL * 0.80); g.closePath(); g.fill(); g.restore();
        }
      } else {
        for (ti = 0; ti < twigs.length; ti++) for (k = 0; k < (twigs.at(ti).d >= 3 ? 7 : 4); k++) {
          tw = twigs.at(ti); side = k % 2 === 0 ? 1 : -1; r1 = rnd(ti * 17 + k, 2.9); r2 = rnd(ti * 31 + k, 7.1); r3 = rnd(ti * 43 + k, 9.7);
          var rot = tw.a + side * (0.42 + r1 * 0.95) + (r2 - 0.5) * 0.5 + Math.PI * 0.5;
          var cx = tw.x + Math.cos(rot - Math.PI * 0.5) * (3.5 + r2 * 11); var cy = tw.y + Math.sin(rot - Math.PI * 0.5) * (3.5 + r2 * 11);
          if (cx < 20 || cx > 492 || cy < 20 || cy > 488) continue;
          var lw = 4.5 + r1 * 3.8; var lh = 9.5 + r2 * 7; var st = 132 + Math.floor(r3 * 85 + tw.d * 10); var s = 0;
          g.save(); g.translate(cx, cy); g.rotate(rot);
          var gr = g.createLinearGradient(-lw, 0, lw, 0);
          gr.addColorStop(0.0, 'rgb(' + Math.floor(st * 0.92) + ',' + Math.min(255, st + 28) + ',' + Math.floor(st * 0.68) + ')'); gr.addColorStop(1.0, 'rgb(' + Math.floor(st * 0.70) + ',' + Math.min(255, st - 4) + ',' + Math.floor(st * 0.52) + ')');
          g.fillStyle = gr; g.beginPath(); g.moveTo(0, -lh);
          for (s = 1; s <= 5; s++) g.lineTo(Math.sin(s / 6 * Math.PI) * lw * (s % 2 === 0 ? 0.95 : 1.10), -lh + s / 6 * lh * 2.0);
          g.lineTo(0, lh);
          for (s = 5; s >= 1; s--) g.lineTo(-Math.sin(s / 6 * Math.PI) * lw * (s % 2 === 0 ? 0.95 : 1.10), -lh + s / 6 * lh * 2.0);
          g.closePath(); g.fill();
          g.strokeStyle = 'rgba(255,255,255,0.38)'; g.lineWidth = 0.7; g.beginPath(); g.moveTo(0, -lh * 0.85); g.lineTo(0, lh * 0.85); g.stroke(); g.restore();
        }
      }
      var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
    },

    // 樹皮 (原本 createCedarBarkTexture)。左右・上下とも継ぎ目なし
    barkTex: function(THREE) {
      var c = document.createElement('canvas'); c.width = 512; c.height = 512; var g = c.getContext('2d');
      var org = !gpu.ownVeg; // PCは原本の樹皮色
      g.fillStyle = org ? '#5a3622' : '#7a5038'; g.fillRect(0, 0, 512, 512);
      var rnd = function(a, b) { var v = Math.sin(a * 91.7 + b * 271.3) * 43758.5453; return v - Math.floor(v); };
      var s = 0; var ox = 0; var oy = 0;
      for (s = 0; s < 460; s++) {
        var x = rnd(s, 1.3) * 512; var y = rnd(s, 4.7) * 512; var w = 2.5 + rnd(s, 7.1) * 7.5; var h = 40.0 + rnd(s, 9.3) * 110.0; var tone = rnd(s, 12.5);
        g.fillStyle = tone > 0.55 ? (org ? 'rgba(138, 86, 54, 0.55)' : 'rgba(176, 124, 88, 0.55)') : (tone > 0.25 ? (org ? 'rgba(64, 36, 20, 0.65)' : 'rgba(84, 52, 34, 0.62)') : (org ? 'rgba(34, 18, 10, 0.72)' : 'rgba(40, 24, 15, 0.72)'));
        for (ox = -512; ox <= 0; ox += 512) for (oy = -512; oy <= 0; oy += 512) {
          g.beginPath(); g.moveTo(x + ox, y + oy); g.lineTo(x + ox + w * 0.6, y + oy + h * 0.35); g.lineTo(x + ox + w * 0.2, y + oy + h * 0.75); g.lineTo(x + ox - w * 0.3, y + oy + h); g.lineTo(x + ox - w * 0.7, y + oy + h * 0.5); g.closePath(); g.fill();
        }
      }
      var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 5); return t;
    },

    // 下草 (原本 makeFloraTex) 0:シダ 1:白い花 2:広葉 3:草
    floraTex: function(THREE, kind) {
      var c = document.createElement('canvas'); c.width = 512; c.height = 512; var g = c.getContext('2d'); g.scale(4, 4); var i = 0;
      if (kind === 0) {
        g.strokeStyle = '#4b5f2a'; g.lineWidth = 1.6; g.beginPath(); g.moveTo(64, 126); g.lineTo(64, 8); g.stroke();
        for (i = 0; i < 26; i++) {
          var u = i / 25; var py = 118 - u * 106; var w = Math.sin(u * Math.PI * 0.88 + 0.15) * 40; var sd = 0;
          for (sd = -1; sd <= 1; sd += 2) {
            var gr = g.createLinearGradient(64, 0, 64 + sd * w, 0); gr.addColorStop(0, i % 2 === 0 ? '#2f5e24' : '#3b702c'); gr.addColorStop(1, '#7fae4c');
            g.fillStyle = gr; g.beginPath(); g.moveTo(64, py + 1.6); g.quadraticCurveTo(64 + sd * w * 0.6, py + 1.8, 64 + sd * w, py - 6.0); g.quadraticCurveTo(64 + sd * w * 0.5, py - 3.4, 64, py - 1.6); g.closePath(); g.fill();
          }
        }
      } else if (kind === 1) {
        g.fillStyle = '#2c5629'; g.beginPath(); g.ellipse(64, 88, 34, 28, 0, 0, Math.PI * 2); g.fill();
        g.strokeStyle = '#8fb88c'; g.lineWidth = 1.2; for (i = -2; i <= 2; i++) { g.beginPath(); g.moveTo(64, 114); g.quadraticCurveTo(64 + i * 12, 88, 64 + i * 15, 66); g.stroke(); }
        g.strokeStyle = '#6c7a58'; g.lineWidth = 1.4; g.beginPath(); g.moveTo(64, 86); g.lineTo(64, 18); g.stroke();
        var fx = new Array(64, 50, 78, 56, 72); var fy = new Array(16, 30, 28, 44, 42); var p = 0;
        for (i = 0; i < 5; i++) {
          g.fillStyle = '#ffffff'; for (p = 0; p < 5; p++) { var a = p * 1.2566 + i; g.beginPath(); g.ellipse(fx.at(i) + Math.cos(a) * 4, fy.at(i) + Math.sin(a) * 4, 3.6, 2.2, a, 0, Math.PI * 2); g.fill(); }
          g.fillStyle = '#fde047'; g.beginPath(); g.arc(fx.at(i), fy.at(i), 1.8, 0, Math.PI * 2); g.fill();
        }
      } else if (kind === 2) {
        var g2 = g.createLinearGradient(20, 0, 108, 0); g2.addColorStop(0, '#3f7a30'); g2.addColorStop(0.5, '#2d5c26'); g2.addColorStop(1, '#4c8a38');
        g.fillStyle = g2; g.beginPath(); g.moveTo(64, 124); g.bezierCurveTo(14, 108, 12, 34, 64, 12); g.bezierCurveTo(116, 34, 114, 108, 64, 124); g.fill();
        g.strokeStyle = '#8cb86a'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(64, 124); g.lineTo(64, 18); g.stroke(); g.lineWidth = 0.7;
        for (i = 0; i < 8; i++) { var vy = 108 - i * 11; g.beginPath(); g.moveTo(64, vy); g.lineTo(64 + 32, vy - 14); g.moveTo(64, vy); g.lineTo(64 - 32, vy - 14); g.stroke(); }
      } else {
        for (i = -5; i <= 5; i++) { g.strokeStyle = i % 3 === 0 ? '#6c9a40' : (i % 2 === 0 ? '#3e7330' : '#2f6026'); g.lineWidth = 2.4; g.beginPath(); g.moveTo(64 + i * 2, 128); g.quadraticCurveTo(64 + i * 8, 68, 64 + i * 11.5, 12 + Math.abs(i) * 5); g.stroke(); }
      }
      var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
    },

    // 原本の葉配置から一部の葉だけを残し、残した葉を少し大きくして密度を保つ (1枚=8頂点の十字板)
    leaves: function(THREE, src, keep, grow, cfg) {
      var P = src.attributes.position.array; var N = src.attributes.normal.array; var U = src.attributes.uv.array; var I = src.index.array; // 先頭1枚(12個)だけを型紙に使う。2枚目以降は16bitの桁あふれで壊れていることがある
      src.computeBoundingBox(); var bb = src.boundingBox; var sz = bb.getSize(new THREE.Vector3()); var ce = bb.getCenter(new THREE.Vector3());
      var R = Math.max(0.5, sz.length() * 0.5); var nL = Math.floor(P.length / 24); var k = 0; var j = 0; var i = 0; var kept = new Array();
      for (k = 0; k < nL; k++) if (this.hash(k * 0.317 + 1.3, cfg.seed * 0.011) < keep) kept.push(k);
      // 順番を混ぜておき、重い端末では先頭の一部だけ描いても均等に間引けるようにする
      var S = this; kept.sort(function(a, b) { return S.hash(a * 0.531, 6.7) - S.hash(b * 0.531, 6.7); });
      var n = kept.length; var p = new Float32Array(n * 24); var q = new Float32Array(n * 24); var uv = new Float32Array(n * 16); var col = new Float32Array(n * 24); var id = new Uint32Array(n * 12);
      for (i = 0; i < n; i++) {
        k = kept.at(i); var b = k * 24; var cx = 0; var cy = 0; var cz = 0;
        for (j = 0; j < 8; j++) { cx += P[b + j * 3] * 0.125; cy += P[b + j * 3 + 1] * 0.125; cz += P[b + j * 3 + 2] * 0.125; }
        var h1 = this.hash(k * 0.71, 3.3); var br = 0.84 + h1 * 0.32; var yl = this.hash(k * 0.37, 8.1) - 0.5;
        if (!gpu.ownVeg) { br = 1.0; yl = 0.0; } // PCは原本の陰影のまま
        for (j = 0; j < 8; j++) {
          var x = cx + (P[b + j * 3] - cx) * grow - ce.x; var y = cy + (P[b + j * 3 + 1] - cy) * grow; var z = cz + (P[b + j * 3 + 2] - cz) * grow - ce.z;
          var vy = y - ce.y; var d = Math.max(0.001, Math.hypot(x, vy, z)); var hr = clampNum((y - bb.min.y) / Math.max(0.1, sz.y), 0.0, 1.0); var o = i * 24 + j * 3; var ao = 1.0; var tp = 1.0;
          if (cfg.mode === 'forest') {
            ao = Math.min(1.0, 0.10 + Math.pow(d / R, 1.45) * 0.82 + Math.max(0.0, vy / d) * 0.24 - (1.0 - hr) * 0.12);
            tp = (cfg.tb - Math.pow(hr, cfg.tp) * cfg.te) * (1.0 + Math.sin(hr * cfg.tf) * cfg.ta * (1.0 - hr * 0.5));
          } else if (cfg.mode === 'bush') ao = 0.36 + hr * 0.64;
          else ao = Math.min(1.0, 0.08 + Math.pow(d / R, 1.35) * 0.82 + Math.max(0.0, vy / d) * 0.28);
          // 法線は樹冠の丸みに沿わせる。単位化した箱に合わせて逆スケールする
          var mx = N[b + j * 3] * 0.14 + x / d * 0.86; var my = N[b + j * 3 + 1] * 0.14 + vy / d * 0.86; var mz = N[b + j * 3 + 2] * 0.14 + z / d * 0.86;
          mx *= sz.x; my *= sz.y; mz *= sz.z; var ml = Math.max(0.0001, Math.hypot(mx, my, mz));
          p[o] = x * tp / sz.x; p[o + 1] = (cfg.mode === 'pad' ? vy : y - bb.min.y) / sz.y; p[o + 2] = z * tp / sz.z;
          q[o] = mx / ml; q[o + 1] = my / ml; q[o + 2] = mz / ml;
          uv[i * 16 + j * 2] = U[k * 16 + j * 2]; uv[i * 16 + j * 2 + 1] = U[k * 16 + j * 2 + 1];
          ao = (gpu.ownVeg ? Math.max(0.06, ao) : ao) * br; col[o] = ao * (1.0 + yl * 0.26); col[o + 1] = ao * (1.0 + yl * 0.08); col[o + 2] = ao * (1.0 - yl * 0.22);
        }
        for (j = 0; j < 12; j++) id[i * 12 + j] = I[j] + i * 8;
      }
      var g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(p, 3)); g.setAttribute('normal', new THREE.BufferAttribute(q, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setIndex(new THREE.BufferAttribute(id, 1));
      return g;
    },

    // 幹と枝を高さ1へ正規化 (原本の根張り・先細りを維持)
    trunk: function(THREE, src, pine) {
      var g = src.clone(); g.computeBoundingBox(); var bb = g.boundingBox; var H = Math.max(0.1, bb.max.y - bb.min.y); var p = g.attributes.position; var i = 0;
      for (i = 0; i < p.count; i++) {
        var y = p.getY(i) - bb.min.y; var u = clampNum(y / H, 0.0, 1.0); var k = 1.0; var wx = 0.0; var wz = 0.0;
        if (pine) {
          k = 1.0 + Math.pow(Math.max(0.0, 1.0 - u / 0.22), 2.2) * 0.75;
          wx = Math.sin(u * Math.PI * 1.45) * 0.48 + Math.pow(u, 1.8) * 0.62; wz = Math.cos(u * Math.PI * 1.2) * 0.22 - 0.14 * u;
        } else k = (1.0 - u * 0.58) * (1.0 + Math.pow(Math.max(0.0, 1.0 - u / 0.16), 2.0) * 0.45);
        p.setXYZ(i, p.getX(i) * k + wx, y, p.getZ(i) * k + wz);
      }
      g.computeVertexNormals();
      var s = (pine ? 0.34 : 1.05) / Math.max(0.1, Math.max(bb.max.x - bb.min.x, bb.max.z - bb.min.z));
      g.scale(s, 1.0 / H, s); g.deleteAttribute('color');
      return g;
    },

    // ---------- iOS系専用: EZTreeを使わない自作の樹木 ----------
    rng: function(seed) { var s = (seed * 2654435761) >>> 0; return function() { s = (s + 0x6D2B79F5) >>> 0; var t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; },

    // 枝先の葉 512px。0:杉(房状) 1:檜(うろこ状の扇) 2:樅(平たい二列) 3:広葉樹
    sprayTex: function(THREE, kind) {
      var c = document.createElement('canvas'); c.width = 512; c.height = 512; var g = c.getContext('2d'); g.clearRect(0, 0, 512, 512); g.lineCap = 'round';
      var R = this.rng(kind * 97 + 11); var i = 0; var k = 0; var sd = 0;
      var shade = function(l, warm) { return 'rgb(' + Math.floor(clampNum(l * (0.70 + warm * 0.34), 0, 255)) + ',' + Math.floor(clampNum(l, 0, 255)) + ',' + Math.floor(clampNum(l * (0.50 - warm * 0.14), 0, 255)) + ')'; };
      var needle = function(x, y, a, len, w, l, warm) { g.fillStyle = shade(l, warm); g.beginPath(); g.moveTo(x - Math.sin(a) * w * 0.5, y + Math.cos(a) * w * 0.5); g.lineTo(x + Math.cos(a) * len * 0.75 - Math.sin(a) * w * 0.4, y + Math.sin(a) * len * 0.75 + Math.cos(a) * w * 0.4); g.lineTo(x + Math.cos(a) * len, y + Math.sin(a) * len); g.lineTo(x + Math.sin(a) * w * 0.5, y - Math.cos(a) * w * 0.5); g.closePath(); g.fill(); };
      // 1本の小枝に葉を並べる (奥→手前の2回塗りで厚みを出す)
      var shoot = function(x, y, a, len, bend, tone) {
        var n = Math.max(4, Math.floor(len / (kind === 1 ? 8.5 : 5.2))); var pass = 0; var s = 0;
        g.strokeStyle = kind === 0 ? '#4d5a2c' : '#5a4228'; g.lineWidth = Math.max(1.6, len * 0.018); g.beginPath(); g.moveTo(x, y); g.quadraticCurveTo(x + Math.cos(a) * len * 0.5, y + Math.sin(a) * len * 0.5, x + Math.cos(a + bend) * len, y + Math.sin(a + bend) * len); g.stroke();
        for (pass = 0; pass < 2; pass++) for (s = 0; s <= n; s++) {
          var u = s / n; var b = a + bend * u; var px = x + Math.cos(a + bend * u * 0.5) * len * u; var py = y + Math.sin(a + bend * u * 0.5) * len * u; var q = 0;
          for (q = -1; q <= 1; q += 2) {
            var l = (pass === 0 ? 78 : 122) * tone * (0.78 + R() * 0.42) * (0.86 + u * 0.32); var warm = R() * 0.5 + u * 0.35;
            if (kind === 0) needle(px, py, b + q * (0.34 + R() * 0.30 + pass * 0.12), 15 + R() * 8 - u * 5, 4.0, l, warm);
            else if (kind === 2) needle(px, py, b + q * (0.92 + R() * 0.26), (17 + R() * 5) * (1.0 - u * 0.45), 4.4, l, warm * 0.6);
            else { g.fillStyle = shade(l, warm); g.save(); g.translate(px, py); g.rotate(b + q * (0.52 + R() * 0.25)); g.beginPath(); g.ellipse(8.5 - u * 3, 0, 10.5 - u * 4, 4.3, 0, 0, Math.PI * 2); g.fill(); g.restore(); }
          }
        }
      };
      if (kind < 3) {
        g.strokeStyle = '#4a3220'; g.lineWidth = 6; g.beginPath(); g.moveTo(256, 510); g.quadraticCurveTo(262, 300, 256, 60); g.stroke();
        var N = kind === 0 ? 15 : (kind === 1 ? 17 : 19);
        for (k = 0; k < 2; k++) for (i = 0; i < N; i++) for (sd = -1; sd <= 1; sd += 2) {
          var u = (i + 0.35 + (sd > 0 ? 0.3 : 0.0)) / N; var y = 486 - u * 410; var prof = Math.pow(Math.sin(Math.PI * Math.min(1.0, 0.16 + u * 0.80)), 0.72); var L = (kind === 0 ? 205 : 225) * prof * (0.80 + R() * 0.28) * (k === 0 ? 0.82 : 1.0);
          if (L < 14) continue;
          var a = -Math.PI * 0.5 + sd * ((kind === 0 ? 0.72 : (kind === 1 ? 0.84 : 0.98)) - u * 0.26 + (R() - 0.5) * 0.16 + (k === 0 ? 0.13 : 0.0));
          shoot(256 + (R() - 0.5) * 4, y, a, L, -sd * (kind === 0 ? 0.42 : 0.24), k === 0 ? 0.70 : 1.0);
          if (kind === 1 && L > 70 && k === 1) { shoot(256 + Math.cos(a) * L * 0.42, y + Math.sin(a) * L * 0.42, a - 0.62, L * 0.40, 0.1, 0.96); shoot(256 + Math.cos(a) * L * 0.42, y + Math.sin(a) * L * 0.42, a + 0.62, L * 0.40, -0.1, 0.92); }
        }
        shoot(256, 96, -Math.PI * 0.5, 84, 0.05, 1.05);
      } else {
        var leaf = function(x, y, a, s, l) {
          g.save(); g.translate(x, y); g.rotate(a + Math.PI * 0.5); var gr = g.createLinearGradient(-s * 0.36, 0, s * 0.36, 0); gr.addColorStop(0.0, shade(l * 1.12, 0.45)); gr.addColorStop(0.49, shade(l * 0.98, 0.35)); gr.addColorStop(0.51, shade(l * 0.80, 0.25)); gr.addColorStop(1.0, shade(l * 0.92, 0.30));
          g.fillStyle = gr; g.beginPath(); g.moveTo(0, 0); g.bezierCurveTo(s * 0.44, -s * 0.22, s * 0.36, -s * 0.72, 0, -s); g.bezierCurveTo(-s * 0.36, -s * 0.72, -s * 0.44, -s * 0.22, 0, 0); g.closePath(); g.fill();
          g.strokeStyle = 'rgba(214,232,160,0.55)'; g.lineWidth = Math.max(0.8, s * 0.022); g.beginPath(); g.moveTo(0, 0); g.lineTo(0, -s * 0.94); g.stroke(); g.lineWidth = Math.max(0.5, s * 0.011); var v = 1;
          for (v = 1; v < 6; v++) { g.beginPath(); g.moveTo(0, -s * v * 0.15); g.lineTo(s * 0.25 * Math.sin(v * 0.5), -s * (v * 0.15 + 0.13)); g.moveTo(0, -s * v * 0.15); g.lineTo(-s * 0.25 * Math.sin(v * 0.5), -s * (v * 0.15 + 0.13)); g.stroke(); }
          g.restore();
        };
        var stems = new Array(new Array(256, 510, -1.57, 430), new Array(256, 410, -2.25, 250), new Array(256, 400, -0.90, 250), new Array(256, 270, -2.10, 175), new Array(256, 265, -1.04, 175));
        for (k = 0; k < 2; k++) for (i = 0; i < stems.length; i++) {
          var st = stems.at(i); var j = 0; g.strokeStyle = '#4e3823'; g.lineWidth = i === 0 ? 5 : 3; g.beginPath(); g.moveTo(st.at(0), st.at(1)); g.lineTo(st.at(0) + Math.cos(st.at(2)) * st.at(3), st.at(1) + Math.sin(st.at(2)) * st.at(3)); g.stroke();
          var nl = Math.floor(st.at(3) / 17);
          for (j = 2; j <= nl; j++) { var t = j / nl; var q = (j + k) % 2 === 0 ? 1 : -1; leaf(st.at(0) + Math.cos(st.at(2)) * st.at(3) * t, st.at(1) + Math.sin(st.at(2)) * st.at(3) * t, st.at(2) + q * (0.95 - t * 0.55 + (R() - 0.5) * 0.5) * (j === nl ? 0.2 : 1.0), 50 + R() * 22, (k === 0 ? 92 : 134) * (0.82 + R() * 0.36)); }
        }
      }
      var T = new THREE.CanvasTexture(c); T.colorSpace = THREE.SRGBColorSpace; return T;
    },

    // 形状の書き込み先。wood:幹と枝(管) / card:葉(しなる2節の板)
    maker: function(THREE) {
      var P = new Array(); var N = new Array(); var U = new Array(); var C = new Array(); var I = new Array();
      return {
        tube: function(pts, sides) {
          var b = P.length / 3; var i = 0; var j = 0; var len = 0.0;
          for (i = 0; i < pts.length; i++) {
            var a = pts.at(Math.max(0, i - 1)); var c = pts.at(Math.min(pts.length - 1, i + 1)); var dx = c.x - a.x; var dy = c.y - a.y; var dz = c.z - a.z; var dl = Math.hypot(dx, dy, dz) || 1.0; dx /= dl; dy /= dl; dz /= dl;
            var hx = Math.abs(dy) > 0.9 ? 1.0 : 0.0; var hy = hx > 0.5 ? 0.0 : 1.0; var ux = hy * dz; var uy = -hx * dz; var uz = hx * dy - hy * dx; var ul = Math.hypot(ux, uy, uz) || 1.0; ux /= ul; uy /= ul; uz /= ul;
            var vx = dy * uz - dz * uy; var vy = dz * ux - dx * uz; var vz = dx * uy - dy * ux; var p = pts.at(i); if (i > 0) { var pr = pts.at(i - 1); len += Math.hypot(p.x - pr.x, p.y - pr.y, p.z - pr.z); }
            for (j = 0; j <= sides; j++) {
              var t = j / sides * Math.PI * 2.0; var ca = Math.cos(t); var sa = Math.sin(t); var nx = ux * ca + vx * sa; var ny = uy * ca + vy * sa; var nz = uz * ca + vz * sa;
              P.push(p.x + nx * p.r, p.y + ny * p.r, p.z + nz * p.r); N.push(nx, ny, nz); U.push(j / sides, len * 0.16); C.push(1, 1, 1);
              if (i < pts.length - 1 && j < sides) { var o = b + i * (sides + 1) + j; I.push(o, o + 1, o + sides + 1, o + 1, o + sides + 2, o + sides + 1); }
            }
          }
        },
        card: function(x, y, z, d, up, len, wid, droop, cen, ao, warm) {
          var sx = d.y * up.z - d.z * up.y; var sy = d.z * up.x - d.x * up.z; var sz = d.x * up.y - d.y * up.x; var sl = Math.hypot(sx, sy, sz) || 1.0; sx /= sl; sy /= sl; sz /= sl;
          var nx = sy * d.z - sz * d.y; var ny = sz * d.x - sx * d.z; var nz = sx * d.y - sy * d.x; if (ny < 0.0) { nx = -nx; ny = -ny; nz = -nz; }
          var b = P.length / 3; var s = 0; var e = 0;
          for (s = 0; s <= 2; s++) {
            var u = s * 0.5; var px = x + d.x * len * u; var py = y + d.y * len * u - droop * u * u * len; var pz = z + d.z * len * u;
            var rx = px - cen.x; var ry = (py - cen.y) * cen.k + 0.35; var rz = pz - cen.z; var rl = Math.hypot(rx, ry, rz) || 1.0;
            var mx = nx * 0.42 + rx / rl * 0.62; var my = ny * 0.42 + ry / rl * 0.62; var mz = nz * 0.42 + rz / rl * 0.62; var ml = Math.hypot(mx, my, mz) || 1.0; var q = ao * (0.72 + 0.28 * u);
            for (e = -1; e <= 1; e += 2) { P.push(px + sx * wid * 0.5 * e, py + sy * wid * 0.5 * e, pz + sz * wid * 0.5 * e); N.push(mx / ml, my / ml, mz / ml); U.push(e * 0.5 + 0.5, u); C.push(q * (1.0 + warm * 0.22), q * (1.0 + warm * 0.06), q * (1.0 - warm * 0.18)); }
            if (s < 2) { var o = b + s * 2; I.push(o, o + 1, o + 2, o + 1, o + 3, o + 2); }
          }
        },
        geo: function(shuffleBy) {
          var g = new THREE.BufferGeometry(); var id = I; var i = 0;
          if (shuffleBy) { // 1枚=12個の番号を混ぜ、先頭だけ描いても均等に間引けるようにする
            var n = I.length / 12; var ord = new Array(); for (i = 0; i < n; i++) ord.push(i); ord.sort(function(a, b) { return shuffleBy(a, 6.7) - shuffleBy(b, 6.7); });
            id = new Array(); ord.forEach(function(k) { var j = 0; for (j = 0; j < 12; j++) id.push(I[k * 12 + j]); });
          }
          g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); if (shuffleBy) g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3));
          g.setIndex(new THREE.BufferAttribute(new Uint32Array(id), 1)); return g;
        }
      };
    },

    FORM: new Array(
      { R: 3.7, c0: 0.13, n: 132, pow: 0.72, tip: 0.10, lo: -0.30, hi: 0.95, droop: 0.10, rise: 0.30, spray: 1.10, r0: 0.30 },
      { R: 4.6, c0: 0.12, n: 126, pow: 0.62, tip: 0.13, lo: -0.12, hi: 0.70, droop: 0.34, rise: -0.05, spray: 1.22, r0: 0.32 },
      { R: 5.0, c0: 0.10, n: 128, pow: 0.90, tip: 0.05, lo: -0.18, hi: 0.55, droop: 0.12, rise: 0.10, spray: 1.18, r0: 0.34 }
    ),

    // 針葉樹 (高さ20m)。幹から輪状に枝を出し、枝の両側へ葉の房を並べる
    conifer: function(THREE, kind, seed, far) {
      var F = this.FORM.at(kind); var R = this.rng(seed); var W = this.maker(THREE); var L = this.maker(THREE); var H = 20.0; var i = 0; var s = 0;
      var ax = (R() - 0.5) * 0.5; var az = (R() - 0.5) * 0.5; var ph = R() * 6.28;
      var axis = function(u) { return { x: ax * Math.sin(u * 2.6 + ph) * u, z: az * Math.sin(u * 2.1 + ph * 1.7) * u }; };
      var trunk = new Array(); for (i = 0; i <= 15; i++) { var u0 = i / 15; var a0 = axis(u0); trunk.push({ x: a0.x, y: u0 * H, z: a0.z, r: F.r0 * Math.pow(1.0 - u0 * 0.965, 0.85) * (1.0 + 0.70 * Math.pow(Math.max(0.0, 1.0 - u0 / 0.07), 2.0)) }); }
      W.tube(trunk, far ? 7 : 11);
      var n = far ? Math.floor(F.n * 0.72) : F.n;
      for (i = 0; i < n; i++) {
        var v = Math.pow((i + R() * 0.6) / n, 0.90); var u = F.c0 + (0.985 - F.c0) * v; var a = i * 2.39996 + (R() - 0.5) * 0.55; var ac = axis(u); var y = u * H;
        var len = F.R * (Math.pow(1.0 - v, F.pow) * (0.70 + 0.30 * Math.min(1.0, v * 6.0)) + F.tip) * (0.78 + R() * 0.40); var el = mixNum(F.lo, F.hi, Math.pow(v, 1.3)) + (R() - 0.5) * 0.20;
        var ca = Math.cos(a); var sa = Math.sin(a); var ce = Math.cos(el); var se = Math.sin(el); var pts = new Array();
        var at = function(t) { return { x: ac.x + ca * ce * len * t, y: y + se * len * t - F.droop * len * t * t + F.rise * len * t * t * t * 0.6, z: ac.z + sa * ce * len * t }; };
        for (s = 0; s <= 3; s++) { var q = at(s / 3); q.r = Math.max(0.010, (0.020 + len * 0.0125) * (1.0 - s / 3 * 0.80)); pts.push(q); }
        if (len > 0.9) W.tube(pts, 4);
        var cen = { x: ac.x, y: y, z: ac.z, k: 0.5 }; var step = (far ? 0.42 : 0.23) * F.spray; var m = Math.max(2, Math.ceil(len / step)); var k = 0; var sd = 0;
        for (k = 0; k <= m; k++) {
          var t = clampNum(0.20 + 0.80 * k / m, 0.0, 1.0); var p = at(t); var p2 = at(Math.min(1.12, t + 0.12)); var dx = p2.x - p.x; var dy = p2.y - p.y; var dz = p2.z - p.z; var dl = Math.hypot(dx, dy, dz) || 1.0; dx /= dl; dy /= dl; dz /= dl;
          var hl = Math.hypot(dx, dz) || 1.0; var bx = -dz / hl; var bz = dx / hl; var ao = clampNum(0.26 + 0.62 * t + 0.16 * v, 0.2, 1.0);
          for (sd = -1; sd <= 1; sd++) {
            if (sd === 0 && k < m && k % 2 === 1) continue;
            var side = sd * (0.86 + R() * 0.30); var d = { x: dx + bx * side, y: dy + (R() - 0.42) * 0.34, z: dz + bz * side }; var nl = Math.hypot(d.x, d.y, d.z) || 1.0; d.x /= nl; d.y /= nl; d.z /= nl;
            var roll = (R() - 0.5) * 1.1; var up = { x: bx * roll - dx * 0.2, y: 1.0, z: bz * roll - dz * 0.2 }; var sz = F.spray * (sd === 0 ? 1.05 : (1.02 - 0.34 * t)) * (0.80 + R() * 0.40) * (0.55 + 0.45 * Math.min(1.0, len / 1.8)) * (far ? 1.10 : 0.80);
            L.card(p.x, p.y, p.z, d, up, sz, sz * 0.86, 0.14 + F.droop * 0.7 + R() * 0.12, cen, ao * (0.84 + R() * 0.32), R() - 0.5);
          }
        }
      }
      return { wood: W.geo(null), leaf: L.geo(this.hash), H: H, R: F.R };
    },

    // 広葉樹 (高さ15m)。樹冠の表面に枝先の目標点を置き、太枝→中枝→小枝の順に結ぶ
    broadleaf: function(THREE, seed, far) {
      var R = this.rng(seed); var W = this.maker(THREE); var L = this.maker(THREE); var H = 15.0; var CR = 5.2; var CY = 9.6; var CH = 5.2; var i = 0; var j = 0; var k = 0; var LIMB = 7; var NT = far ? 62 : 96;
      var lx = (R() - 0.5) * 1.0; var lz = (R() - 0.5) * 1.0; var spine = function(u) { return { x: lx * u * u, y: u * 9.0, z: lz * u * u }; };
      var tr = new Array(); for (i = 0; i <= 9; i++) { var s0 = spine(i / 9); s0.r = 0.36 * Math.pow(1.0 - i / 9 * 0.80, 0.9) * (1.0 + 0.8 * Math.pow(Math.max(0.0, 1.0 - i / 9 / 0.13), 2.0)); tr.push(s0); } W.tube(tr, far ? 7 : 11);
      var limbs = new Array(); for (i = 0; i < LIMB; i++) { var g0 = spine(0.36 + 0.62 * i / (LIMB - 1)); var a0 = i * 2.4 + R() * 0.6; limbs.push({ b: g0, a: a0, y: CY - CH * 0.42 + CH * 1.15 * i / (LIMB - 1), pts: new Array() }); }
      for (i = 0; i < NT; i++) {
        var f = (i + 0.5) / NT; var cy = 1.0 - f * 1.62; var rr = Math.sqrt(Math.max(0.0, 1.0 - cy * cy)); var a = i * 2.39996 + (R() - 0.5) * 0.5; var sh = (i % 4 === 0 ? 0.58 : 0.86) + R() * 0.18; var lump = 1.0 + 0.16 * Math.sin(a * 3.0 + seed) * Math.sin(cy * 4.0 + seed * 1.3);
        var T = { x: lx + Math.cos(a) * rr * CR * sh * lump, y: CY + cy * CH * sh, z: lz + Math.sin(a) * rr * CR * sh * lump }; var best = 0; var bd = 1e9;
        for (j = 0; j < LIMB; j++) { var M = limbs.at(j); var dd = Math.hypot(T.x - M.b.x - Math.cos(M.a) * CR * 0.45, (T.y - M.y) * 1.1, T.z - M.b.z - Math.sin(M.a) * CR * 0.45); if (dd < bd) { bd = dd; best = j; } }
        limbs.at(best).pts.push(T);
      }
      var arc = function(A, B, r0, r1, lift, sides) { var o = new Array(); var s = 0; for (s = 0; s <= 4; s++) { var u = s / 4; o.push({ x: mixNum(A.x, B.x, u), y: mixNum(A.y, B.y, u) + Math.sin(u * Math.PI) * lift, z: mixNum(A.z, B.z, u), r: mixNum(r0, r1, u) }); } W.tube(o, sides); return o; };
      var cen = { x: lx, y: CY - 1.2, z: lz, k: 0.9 };
      for (j = 0; j < LIMB; j++) {
        var B = limbs.at(j); if (B.pts.length === 0) continue; var mx = 0; var my = 0; var mz = 0; B.pts.forEach(function(p) { mx += p.x; my += p.y; mz += p.z; }); mx /= B.pts.length; my /= B.pts.length; mz /= B.pts.length;
        var E = { x: mixNum(B.b.x, mx, 0.66), y: mixNum(B.b.y, my, 0.66), z: mixNum(B.b.z, mz, 0.66) }; var limb = arc(B.b, E, 0.17, 0.075, 0.35, 6);
        for (k = 0; k < B.pts.length; k++) {
          var Q = B.pts.at(k); var S = limb.at(2 + k % 3); var tw = arc(S, Q, 0.055, 0.014, 0.22, 4); var q = 0; var nc = far ? 18 : 34;
          for (q = 0; q < nc; q++) {
            var t = 0.34 + 0.66 * (q + R() * 0.5) / nc; var ti = Math.min(3, Math.floor(t * 4)); var tf = t * 4 - ti; var A1 = tw.at(ti); var A2 = tw.at(ti + 1); var px = mixNum(A1.x, A2.x, tf); var py = mixNum(A1.y, A2.y, tf); var pz = mixNum(A1.z, A2.z, tf);
            var ox = px - cen.x; var oy = py - cen.y; var oz = pz - cen.z; var ol = Math.hypot(ox, oy, oz) || 1.0; var d = { x: ox / ol * 0.75 + (R() - 0.5) * 1.5, y: oy / ol * 0.5 + (R() - 0.35) * 1.0, z: oz / ol * 0.75 + (R() - 0.5) * 1.5 }; var dl = Math.hypot(d.x, d.y, d.z) || 1.0; d.x /= dl; d.y /= dl; d.z /= dl;
            var sz = (0.92 + R() * 0.42) * (far ? 1.16 : 0.80); var e = clampNum(ol / CR, 0.0, 1.1);
            L.card(px, py, pz, d, { x: (R() - 0.5) * 1.2, y: 1.0, z: (R() - 0.5) * 1.2 }, sz, sz * 0.92, 0.16 + R() * 0.14, cen, clampNum(0.16 + 0.66 * e * e + 0.20 * clampNum(oy / CH, -0.5, 1.0), 0.16, 1.0) * (0.84 + R() * 0.32), R() - 0.5);
          }
        }
      }
      return { wood: W.geo(null), leaf: L.geo(this.hash), H: H, R: CR };
    },

    // 低木 (幅1・高さ1の箱に収まる株立ち)
    shrub: function(THREE, seed) {
      var R = this.rng(seed); var L = this.maker(THREE); var i = 0; var cen = { x: 0, y: 0.12, z: 0, k: 1.0 };
      for (i = 0; i < 330; i++) {
        var f = (i + 0.5) / 330; var cy = 1.0 - f * 1.08; var rr = Math.sqrt(Math.max(0.0, 1.0 - cy * cy)); var a = i * 2.39996; var sh = 0.45 + 0.55 * Math.pow(R(), 0.45); var x = Math.cos(a) * rr * 0.29 * sh; var y = 0.10 + Math.max(0.0, cy) * 0.66 * sh; var z = Math.sin(a) * rr * 0.29 * sh;
        var d = { x: Math.cos(a) * rr + (R() - 0.5) * 0.9, y: 0.35 + cy * 0.8 + (R() - 0.5) * 0.5, z: Math.sin(a) * rr + (R() - 0.5) * 0.9 }; var dl = Math.hypot(d.x, d.y, d.z) || 1.0; d.x /= dl; d.y /= dl; d.z /= dl; var sz = 0.20 + R() * 0.09;
        L.card(x, y, z, d, { x: (R() - 0.5) * 1.3, y: 1.0, z: (R() - 0.5) * 1.3 }, sz, sz * 0.92, 0.18, cen, (0.30 + 0.45 * sh + 0.25 * y) * (0.84 + R() * 0.30), R() - 0.5);
      }
      return L.geo(this.hash);
    },

    // 松の枝葉のかたまり (実寸 幅12.5m・厚さ3.3m を幅1・高さ1へ縮める)。皿状に葉の房を並べ、下から枝で支える
    pinePad: function(THREE, seed) {
      var R = this.rng(seed); var L = this.maker(THREE); var W = this.maker(THREE); var i = 0; var k = 0; var n = 44; var RX = 5.4;
      for (i = 0; i < n; i++) {
        var a = i * 2.39996 + R() * 0.5; var f = Math.sqrt((i + 0.4) / n); var r = RX * f * (0.90 + R() * 0.18) * (1.0 + 0.14 * Math.sin(a * 3.0 + seed)); var cx = Math.cos(a) * r; var cz = Math.sin(a) * r; var cy = 0.95 * (1.0 - f * f) - 0.35 + (R() - 0.5) * 0.55;
        var pts = new Array(); var s = 0; for (s = 0; s <= 3; s++) { var u = s / 3; pts.push({ x: cx * u, y: mixNum(-1.35, cy - 0.12, Math.pow(u, 0.7)), z: cz * u, r: mixNum(0.075, 0.018, u) }); } if (i % 2 === 0) W.tube(pts, 4);
        var cen = { x: cx * 0.75, y: cy - 0.7, z: cz * 0.75, k: 1.0 }; var ed = 0.62 + 0.38 * f;
        for (k = 0; k < 17; k++) {
          var b = k * 2.39996 + R() * 0.7; var q = Math.sqrt((k + 0.5) / 17) * 0.85; var el = 0.25 + (1.0 - q) * 0.9 + (R() - 0.5) * 0.4; var d = { x: Math.cos(b) * Math.cos(el) + Math.cos(a) * f * 0.35, y: Math.sin(el) * 0.75, z: Math.sin(b) * Math.cos(el) + Math.sin(a) * f * 0.35 }; var dl = Math.hypot(d.x, d.y, d.z) || 1.0; d.x /= dl; d.y /= dl; d.z /= dl; var sz = 0.92 + R() * 0.42;
          L.card(cx + Math.cos(b) * q * 0.55, cy + (R() - 0.5) * 0.22, cz + Math.sin(b) * q * 0.55, d, { x: (R() - 0.5) * 0.9, y: 1.0, z: (R() - 0.5) * 0.9 }, sz, sz * 0.90, 0.10 + R() * 0.10, cen, clampNum(ed * (0.55 + 0.55 * Math.sin(el)), 0.2, 1.0) * (0.84 + R() * 0.32), R() - 0.5);
        }
      }
      var lf = L.geo(this.hash); var wd = W.geo(null); lf.scale(1.0 / 12.5, 1.0 / 3.3, 1.0 / 12.5); wd.scale(1.0 / 12.5, 1.0 / 3.3, 1.0 / 12.5); return { leaf: lf, wood: wd };
    },
    // 松の幹 (高さ9.5m)。根元が太く、緩く曲がりながら枝葉の中心へ伸びる
    pineTrunk: function(THREE, seed) {
      var R = this.rng(seed); var W = this.maker(THREE); var i = 0; var ph = R() * 6.28; var pts = new Array(); var at = function(u) { return { x: Math.sin(u * 5.2 + ph) * 0.24 * Math.sin(u * 3.14), y: u * 9.5, z: Math.cos(u * 4.4 + ph) * 0.20 * Math.sin(u * 3.14) }; };
      for (i = 0; i <= 14; i++) { var u = i / 14; var p = at(u); p.r = 0.27 * Math.pow(1.0 - u * 0.86, 0.85) * (1.0 + 0.8 * Math.pow(Math.max(0.0, 1.0 - u / 0.10), 2.0)); pts.push(p); } W.tube(pts, 9);
      for (i = 0; i < 7; i++) { var v = 0.42 + i * 0.075; var o = at(v); var a = i * 2.4 + ph; var l = 1.9 - i * 0.12; W.tube(new Array({ x: o.x, y: o.y, z: o.z, r: 0.085 }, { x: o.x + Math.cos(a) * l * 0.5, y: o.y + 0.30, z: o.z + Math.sin(a) * l * 0.5, r: 0.055 }, { x: o.x + Math.cos(a) * l, y: o.y + 0.42, z: o.z + Math.sin(a) * l, r: 0.022 }), 5); }
      var g = W.geo(null); g.scale(1.0 / 14.5, 1.0 / 9.5, 1.0 / 14.5); return g;
    },

    grow: function(layer, preset, seed, opt) {
      var t = new layer.EZTree(); t.loadPreset(preset); var o = t.options; o.seed = seed; var k;
      var B = o.branch || {};
      if (B.gnarliness) for (k in B.gnarliness) B.gnarliness[k] *= opt.gnarl;
      if (opt.len !== undefined && B.length) for (k in B.length) if (Number(k) >= 1) B.length[k] *= opt.len;
      if (opt.sect !== undefined && B.sections) for (k in B.sections) B.sections[k] = Math.max(gpu.isAndroid ? 2 : 4, Math.floor(B.sections[k] * opt.sect));
      if (opt.segm !== undefined && B.segments) for (k in B.segments) B.segments[k] = Math.max(3, Math.round(B.segments[k] * opt.segm));
      if (opt.force && B.force) { B.force.direction.x = opt.force.at(0); B.force.direction.y = opt.force.at(1); B.force.direction.z = opt.force.at(2); B.force.strength = opt.force.at(3); }
      if (o.leaves) { o.leaves.count = opt.leafCnt; o.leaves.size = (o.leaves.size || 2.0) * opt.leafSz; }
      t.generate(); return t;
    },

    inst: function(layer, set, geo, map, list, o) {
      var THREE = layer.THREE; if (list.length === 0) return null;
      var Mt = gpu.ownVeg ? THREE.MeshStandardMaterial : THREE.MeshLambertMaterial; // PCは計算の軽い拡散反射 (原本も粗さ0.8前後でつやはほぼ無い)
      var m = new Mt({ map: map, color: o.color === undefined ? 0xffffff : o.color, alphaTest: o.cut || 0.0, side: THREE.DoubleSide, vertexColors: Boolean(geo.attributes.color), emissive: 0x000000 });
      if (gpu.ownVeg) m.roughness = 0.8;
      var me = new THREE.InstancedMesh(geo, m, list.length); var w = new THREE.Color(0xffffff); var i = 0;
      for (i = 0; i < list.length; i++) me.setColorAt(i, w);
      me.frustumCulled = false; me.userData.real = { kind: o.kind, trans: o.trans || 0.0, flut: o.flut || 0.0, snow: o.snow || 0.0, sway: o.sway || 0.0 };
      set.root.add(me); return me;
    },

    // 見えない地形: 木の根元を隠し、木の影だけを背景の地面に落とす
    ground: function(layer, set, x0, x1, z0, z1, step, drop, fn) {
      var THREE = layer.THREE; var nx = Math.round((x1 - x0) / step); var nz = Math.round((z1 - z0) / step); var P = new Float32Array((nx + 1) * (nz + 1) * 3); var I = new Array(); var i = 0; var j = 0;
      for (j = 0; j <= nz; j++) for (i = 0; i <= nx; i++) {
        var x = x0 + i * step; var z = z0 + j * step; var o = (j * (nx + 1) + i) * 3;
        P[o] = x; P[o + 1] = fn.call(this, x, z) - drop; P[o + 2] = -z;
        if (i < nx && j < nz) { var a = j * (nx + 1) + i; I.push(a, a + 1, a + nx + 1, a + 1, a + nx + 2, a + nx + 1); }
      }
      var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(P, 3)); g.setIndex(I);
      this.occluder(layer, set, g);
    },
    occluder: function(layer, set, geo) {
      var THREE = layer.THREE; var m = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
      var me = new THREE.InstancedMesh(geo, m, 1); me.setMatrixAt(0, new THREE.Matrix4()); me.frustumCulled = false; me.userData.real = { kind: 4, trans: 0.0, flut: 0.0, snow: 0.0, sway: 0.0 };
      set.root.add(me);
    },

    ROCKS8: new Array(
      { cx: -6.8, cy: 0.35, cz: 16.2, rx: 3.4, ry: 1.8, rz: 2.8, seed: 1.3, zx: 5.2, zz: 4.5 }, { cx: 10.8, cy: 0.92, cz: 22.2, rx: 4.6, ry: 2.7, rz: 3.7, seed: 3.7, zx: 6.6, zz: 5.5 },
      { cx: -31.5, cy: 1.35, cz: 36.0, rx: 5.6, ry: 3.4, rz: 4.6, seed: 5.2, zx: 7.8, zz: 6.6 }, { cx: -8.2, cy: 1.12, cz: 37.5, rx: 4.9, ry: 2.8, rz: 3.9, seed: 7.1, zx: 6.9, zz: 5.7 }
    ),
    SPECIES8: new Array(
      { seed: 8812, preset: 'Pine Large', len: 0.22, force: 0.004, cnt: 210, sz: 1.62, tf: 26.0, ta: 0.14, tp: 0.92, tb: 1.28, te: 0.88, w: 0.96, h: 1.06, bark: 0x7c4c34, leaf: new Array(0.062, 0.22, 0.068), aut: new Array(0.10, 0.21, 0.06), win: new Array(0.08, 0.20, 0.12), broad: false, keep: 0.36 },
      { seed: 4429, preset: 'Pine Large', len: 0.27, force: 0.008, cnt: 225, sz: 1.70, tf: 16.0, ta: 0.11, tp: 0.72, tb: 1.38, te: 0.92, w: 1.20, h: 0.96, bark: 0x8a644e, leaf: new Array(0.082, 0.26, 0.078), aut: new Array(0.13, 0.25, 0.07), win: new Array(0.10, 0.23, 0.14), broad: false, keep: 0.34 },
      { seed: 6173, preset: 'Pine Large', len: 0.32, force: 0.013, cnt: 220, sz: 1.66, tf: 34.0, ta: 0.20, tp: 1.04, tb: 1.46, te: 0.96, w: 1.30, h: 1.04, bark: 0x5c4a40, leaf: new Array(0.048, 0.19, 0.074), aut: new Array(0.08, 0.18, 0.06), win: new Array(0.07, 0.19, 0.12), broad: false, keep: 0.34 },
      { seed: 4021, preset: 'Ash Large', len: 0.92, force: 0.006, cnt: 220, sz: 1.85, tf: 8.0, ta: 0.08, tp: 0.48, tb: 1.35, te: 0.38, w: 1.38, h: 0.86, bark: 0x7a6856, leaf: new Array(0.22, 0.48, 0.12), aut: new Array(0.84, 0.32, 0.06), win: new Array(0.22, 0.20, 0.18), broad: true, keep: 0.17 }
    ),

    // 原本 SPOT 8 の配置規則。地面の高さだけこの版の背景に合わせる
    plan8: function() {
      var S = this; var H = function(x, y) { return S.hash(x, y); }; var fr = this.fr; var lists = new Array(new Array(), new Array(), new Array(), new Array()); var cx = 0; var cz = 0; var i = 0; var k = 0;
      var put = function(x, z, seed, pick, mul, r1, r2, rot, sh) {
        var c = S.SPECIES8.at(pick);
        lists.at(pick).push({ x: x, y: S.groundY8(x, z) - 0.45, z: z, h: (9.2 + r1 * 5.2) * c.h, r: (2.15 + r2 * 0.90) * c.w, mul: mul, seed: seed, rot: rot * 6.28318, shade: 0.88 + sh * 0.24 });
      };
      for (cx = -5; cx <= 4; cx++) for (cz = 1; cz <= 8; cz++) {
        var h = H(cx + 7.3, cz + 2.9); if (h <= 0.34) continue;
        var x = (cx + 0.5) * 6.4 + (H(cx, cz) - 0.5) * 1.4; var z = (cz + 0.5) * 7.0 + (H(cx + 4.1, cz + 8.2) - 0.5) * 1.4;
        if (z <= 13.5 || z >= 62.0 || this.ROCKS8.some(function(r) { return Math.hypot((x - r.cx) / r.zx, (z - r.cz) / r.zz) < 1.0; })) continue;
        var y = this.groundY8(x, z); var re = 9.6 + Math.sin(z * 0.15 + 0.6) * 1.2;
        if (!((x > -32.0 && x < this.centerX8(z) - 7.4 && y > 0.25) || (x > re + 1.6 && x < 25.5 && z > 14.5 && z < 44.0 && y > 0.45))) continue;
        var sd = cx * 4.7 + cz * 6.1; var roll = fr(sd * 3.17 + h * 7.1);
        put(x, z, sd, roll > 0.78 ? 3 : Math.floor(roll * 3.84) % 3, 1.0, fr(sd * 0.61), fr(sd * 0.37), fr(sd * 1.37), fr(sd * 5.3));
      }
      var ex = new Array(14.2, 16.8, -53.5, -47.2, -41.0, -35.0, 11.6, 15.4, 8.8, 14.2, 18.0, 17.6); var ez = new Array(14.8, 14.2, 4.2, 6.2, 8.2, 10.2, 48.8, 46.2, 51.5, 52.8, 49.5, 11.8);
      for (i = 0; i < ex.length; i++) {
        var pr = H(i, 21.7); var am = i < 2 ? 0.8 : 1.4;
        put(ex.at(i) + (H(i, 3.1) - 0.5) * am, ez.at(i) + (H(i, 5.9) - 0.5) * am, H(i, 9.1) * 100.0, pr > 0.78 ? 3 : Math.floor(H(i, 13.3) * 3.0) % 3, i < 2 ? 0.72 : 0.68, H(i, 15.1), H(i, 17.3), H(i, 19.9), H(i, 23.3));
      }
      var safe = function(x1, z1) {
        if (z1 < 11.5 || z1 > 52.0 || x1 < -54.0 || x1 > 25.0 || Math.abs(x1 - S.centerX8(z1)) < 8.8) return false;
        var y1 = S.groundY8(x1, z1); if (y1 < 0.82 || y1 > 5.2) return false;
        return !S.ROCKS8.some(function(r) { return Math.hypot((x1 - r.cx) / (r.rx + 1.4), (z1 - r.cz) / (r.rz + 1.4)) < 1.0; });
      };
      var bush = new Array(); var flora = new Array(new Array(), new Array(), new Array(), new Array()); var li = 0; var a = 0; var d = 0; var px = 0; var pz = 0;
      var plant = function(kind, x2, z2, sc, rot) { flora.at(kind).push({ x: x2, y: S.groundY8(x2, z2) - 0.04, z: z2, sc: sc, rot: rot }); };
      for (li = 0; li < 4; li++) for (i = 0; i < lists.at(li).length; i++) {
        var tr = lists.at(li).at(i);
        for (k = 0; k < 2; k++) {
          a = fr(tr.seed * 1.9 + k * 3.7) * 6.28318; d = 0.65 + fr(tr.seed + k * 2.1) * 1.65; px = tr.x + Math.cos(a) * d; pz = tr.z + Math.sin(a) * d;
          if (safe(px, pz)) bush.push({ x: px, y: this.groundY8(px, pz) - 0.12, z: pz, sx: 1.8 + fr(px) * 1.4, sy: 1.2 + fr(pz) * 1.1, rot: a, seed: px + pz });
        }
        for (k = 0; k < 2; k++) {
          a = fr(tr.seed * 3.1 + k * 2.3) * 6.28318; d = 1.05 + fr(tr.seed + k * 5.7) * 1.35; px = tr.x + Math.cos(a) * d; pz = tr.z + Math.sin(a) * d;
          if (safe(px, pz)) plant(Math.floor(fr(px * 1.7 + pz * 2.9) * 4.0) % 4, px, pz, 0.78 + fr(px + pz) * 0.48, a);
        }
      }
      for (i = 0; i < 36; i++) { px = -34.0 + fr(i * 17.3) * 56.0; pz = 13.0 + fr(i * 29.1) * 28.0; if (safe(px, pz)) plant(i % 4, px, pz, 0.72 + fr(i * 7.7) * 0.46, fr(i * 3.3) * 6.28); }
      return { lists: lists, bush: bush, flora: flora };
    },

    // 原本 SPOT 4 の配置規則 (松と低木)
    plan4: function() {
      var tree = new Array(); var bush = new Array(); var fr = this.fr; var x = 0; var z = 0; var sd = 0; var px = 0; var pz = 0; var gy = 0;
      for (x = -48.0; x <= -6.0; x += 4.6) for (z = 34.0; z <= 128.0; z += 5.0) {
        sd = this.hash(x * 1.9, z * 2.3); if (sd < 0.36) continue;
        px = x + (fr(sd * 13.7) - 0.5) * 2.6; pz = z + (fr(sd * 29.1) - 0.5) * 2.8; gy = this.plantY4(px, pz); if (gy < 16.5) continue;
        var edge = gy - this.plantY4(px + 2.4, pz - 1.6) > 1.35; var lift = Math.max(0.0, gy - this.groundY4(px, pz)); // 原本の木は地面から浮くことがあるので、幹だけ地面まで伸ばす
        tree.push({ x: px, y: gy - 0.45, lift: lift, z: pz, h: (edge ? 7.2 : 9.4) + fr(sd * 17.9) * 4.2, r: (edge ? 4.4 : 5.0) + fr(sd * 53.7) * 1.85, lean: edge ? 0.28 + fr(sd * 61.1) * 0.22 : 0.12 + (fr(sd * 61.1) - 0.5) * 0.24, seed: sd, shade: 0.72 + fr(sd * 7.3) * 0.28 });
      }
      for (x = -46.0; x <= -6.5; x += 3.4) for (z = 36.0; z <= 122.0; z += 4.0) {
        sd = this.hash(x * 3.1, z * 4.7); if (sd < 0.44) continue;
        px = x + (fr(sd * 19.3) - 0.5) * 2.0; pz = z + (fr(sd * 37.9) - 0.5) * 2.0; gy = this.plantY4(px, pz); if (gy < 15.8) continue; var g4 = this.groundY4(px, pz); gy = clampNum(gy, g4 - 0.5, g4 + 0.6); // 宙に浮く低木だけ地面へ寄せる
        bush.push({ x: px, y: gy - 0.18, z: pz, sx: 2.2 + fr(sd * 11.1) * 1.7, sy: 0.95 + fr(sd * 23.7) * 0.70, rot: sd * 6.283, seed: sd });
      }
      return { tree: tree, bush: bush };
    },

    clump: function(THREE, blades, bw, bh, droop) {
      var P = new Array(); var U = new Array(); var C = new Array(); var N = new Array(); var I = new Array(); var b = 0; var s = 0; var SEG = 4;
      for (b = 0; b < blades; b++) {
        var a = b / blades * Math.PI * 2.0 + (b % 2) * 0.22; var ca = Math.cos(a); var sa = Math.sin(a); var rc = bw * (0.85 + (b % 3) * 0.12); var th = bh * (0.82 + ((b * 7) % 5) * 0.06); var base = P.length / 3;
        for (s = 0; s <= SEG; s++) {
          var u = s / SEG; var r = 0.04 + rc * u; var y = th * Math.sin(u * Math.PI * 0.62) - droop * u * u; var w = bw * 0.48 * (1.0 - u * 0.35); var ao = 0.34 + u * 0.66;
          P.push(ca * r - sa * w, y, sa * r + ca * w, ca * r + sa * w, y, sa * r - ca * w); U.push(0, u, 1, u); C.push(ao, ao, ao, ao, ao, ao);
          N.push(ca * 0.4 - sa * 0.25, 0.86, sa * 0.4 + ca * 0.25, ca * 0.4 + sa * 0.25, 0.86, sa * 0.4 - ca * 0.25);
          if (s < SEG) { var q = base + s * 2; I.push(q, q + 1, q + 2, q + 1, q + 3, q + 2); }
        }
      }
      var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); g.setAttribute('color', new THREE.Float32BufferAttribute(C, 3)); g.setIndex(I); return g;
    },

    shared: function(THREE, name, make) { if (!this.tex[name]) this.tex[name] = make.call(this, THREE); return this.tex[name]; },

    prepare: async function(layer, spot) {
      var set = { state: 'busy', shown: false, root: new layer.THREE.Group(), groups: new Array(), bush: null, bushList: new Array(), flora: new Array(), key: '' };
      this.sets[spot] = set;
      var THREE = layer.THREE; var S = this; var rest = function() { return new Promise(function(r) { setTimeout(r, gpu.isApple ? 30 : 8); }); }; var i = 0; var j = 0; var t = null; var conT = null;
      try {
        var own = gpu.isApple; // iOS系は EZTree を使わない
        if (!own && !layer.EZTree) throw new Error('EZTree unavailable');
        await rest();
        var bark = this.shared(THREE, 'bark', this.barkTex); var broadT = this.shared(THREE, own ? 'spray3' : 'broad', function(T3) { return own ? S.sprayTex(T3, 3) : S.leafTex(T3, 2); }); await rest();
        var camX = spot === 8 ? 4.6 : -0.35; var camZ = spot === 8 ? 5.6 : 16.2;
        // 手前から順に描くと、隠れる葉の計算を減らせる
        var near = function(a, b) { return Math.hypot(a.x - camX, a.z - camZ) - Math.hypot(b.x - camX, b.z - camZ); };
        if (!own) t = this.grow(layer, 'Oak Small', 3317, spot === 8 ? { gnarl: 1.0, leafCnt: 140, leafSz: 1.65 } : { gnarl: 0.65, leafCnt: 130, leafSz: 1.45, force: new Array(0.35, -0.35, -0.25, 0.0119) });
        // 葉の枚数: PCは多め、Androidは控えめ (減らした分は1枚を大きくする)
        var kM = gpu.ownVeg ? (gpu.isAndroid ? 0.36 : 1.0) : 1.0; var gM = gpu.ownVeg ? (gpu.isAndroid ? 1.52 : 1.0) : 1.0;
        var bushGeo = own ? this.shrub(THREE, 3317) : this.leaves(THREE, t.leavesMesh.geometry, (spot === 8 ? 0.15 : (gpu.ownVeg ? 0.09 : 0.14)) * kM, (spot === 8 ? 1.75 : (gpu.ownVeg ? 2.0 : 1.72)) * gM, { seed: 3317, mode: spot === 8 ? 'bush' : 'pad' }); await rest();
        if (spot === 8) {
          var plan = this.plan8(); if (!own) conT = this.shared(THREE, 'conif', function(T3) { return S.leafTex(T3, 0); }); await rest();
          for (i = 0; own && i < 4; i++) {
            // 樹種ごとに 手前2種類+遠景1種類 の木を作り、同じ形が並ばないようにする
            var cs = this.SPECIES8.at(i); var ls = plan.lists.at(i).sort(near); var kd = i; if (ls.length === 0) continue; var tx = i === 3 ? broadT : this.shared(THREE, 'spray' + i, function(T3) { return S.sprayTex(T3, kd); }); await rest();
            for (j = 0; j < 3; j++) {
              var pt = ls.filter(function(o, q) { var isFar = Math.hypot(o.x - camX, o.z - camZ) >= 34.0; return j === 2 ? isFar : (!isFar && q % 2 === j); }); if (pt.length === 0) continue;
              var md = i === 3 ? this.broadleaf(THREE, cs.seed + j * 17, j === 2) : this.conifer(THREE, i, cs.seed + j * 17, j === 2); await rest();
              var gw = this.inst(layer, set, md.wood, bark, pt, { kind: 2, sway: 1.0 }); var gl = this.inst(layer, set, md.leaf, tx, pt, { kind: 1, cut: 0.34, trans: i === 3 ? 1.0 : 0.60, flut: i === 3 ? 0.050 : 0.028, snow: 1.0, sway: 1.0 });
              gw.userData.real.tall = md.H; gl.userData.real.tall = md.H; set.groups.push({ cfg: cs, list: pt, trunk: gw, leaf: gl, form: md });
            }
          }
          for (i = 0; !own && i < 4; i++) {
            var c = this.SPECIES8.at(i); var list = plan.lists.at(i); if (list.length === 0) continue;
            t = this.grow(layer, c.preset, c.seed, { gnarl: 0.08, len: c.len, sect: gpu.isAndroid ? 0.38 : 0.7, segm: gpu.isAndroid ? 0.55 : (gpu.ownVeg ? undefined : 0.75), force: new Array(0, -1, 0, c.force), leafCnt: c.cnt, leafSz: c.sz });
            var bg = this.trunk(THREE, t.branchesMesh.geometry, false); await rest();
            var cut = function(o) { return Math.hypot(o.x - camX, o.z - camZ) < 34.0; };
            for (j = 0; j < 2; j++) {
              var part = list.filter(function(o) { return cut(o) === (j === 0); }).sort(near); if (part.length === 0) continue;
              var lf = { seed: c.seed, mode: 'forest', tf: c.tf, ta: c.ta, tp: c.tp, tb: c.tb, te: c.te };
              var lg = this.leaves(THREE, t.leavesMesh.geometry, (j === 0 ? c.keep : c.keep * (gpu.ownVeg ? 0.42 : 0.56)) * kM, (j === 0 ? 1.34 : 1.85) * gM, lf); await rest();
              set.groups.push({ cfg: c, list: part, trunk: this.inst(layer, set, bg, bark, part, { kind: 2, sway: 1.0 }), leaf: this.inst(layer, set, lg, c.broad ? broadT : conT, part, { kind: 1, cut: c.broad ? 0.34 : 0.30, trans: c.broad ? 1.0 : 0.55, flut: c.broad ? 0.060 : 0.030, snow: 1.0, sway: 1.0 }) });
            }
          }
          set.bushList = plan.bush.sort(near); set.bush = this.inst(layer, set, bushGeo, broadT, set.bushList, { kind: 1, cut: 0.34, trans: 0.9, flut: 0.045, snow: 0.9 });
          var fs = new Array(new Array(9, 0.72, 0.64, 0.24), new Array(5, 0.46, 0.48, 0.08), new Array(6, 0.68, 0.52, 0.16), new Array(7, 0.56, 0.68, 0.22));
          for (i = 0; i < 4; i++) {
            var fl = plan.flora.at(i).sort(near); var sp = fs.at(i); if (fl.length === 0) continue; var kind = i;
            var ft = this.shared(THREE, 'flora' + i, function(T3) { return S.floraTex(T3, kind); });
            set.flora.push({ kind: i, list: fl, mesh: this.inst(layer, set, this.clump(THREE, sp.at(0), sp.at(1), sp.at(2), sp.at(3)), ft, fl, { kind: 3, cut: 0.36, trans: 0.9, flut: 0.10, snow: 0.7 }) });
          }
          await rest();
          this.ground(layer, set, -56.0, 34.0, 4.0, 100.0, 1.0, 0.10, this.groundY8); await rest();
          this.nk = 0.0009765625;
          for (i = 0; i < this.ROCKS8.length; i++) {
            var r = this.ROCKS8.at(i); var ico = new THREE.IcosahedronGeometry(1.0, 6); var ip = ico.attributes.position;
            for (j = 0; j < ip.count; j++) {
              var nx = ip.getX(j); var ny = ip.getY(j); var nz = ip.getZ(j); var wx = r.cx + nx * r.rx; var wy = r.cy + ny * r.ry; var wz = r.cz + nz * r.rz;
              var k = 0.985 * (1.0 + this.fbm(wx * 0.45 + r.seed, wz * 0.45 + r.seed * 1.9) * 0.22 - Math.pow(Math.max(0.0, 1.0 - Math.abs(this.noise(wx * 1.4 + wy * 1.1 + r.seed, wz * 1.4 + wy * 1.1 + r.seed, 0) * 2.0 - 1.0)), 6.0) * 0.06);
              ip.setXYZ(j, r.cx + nx * r.rx * k, r.cy + ny * r.ry * k, -(r.cz + nz * r.rz * k));
            }
            this.occluder(layer, set, ico);
          }
          this.nk = 0.00048828125;
        } else {
          var p4 = this.plan4(); var pineT = this.shared(THREE, 'pine', function(T3) { return S.leafTex(T3, 1); }); await rest();
          var bend = new Array(0.85, -0.35, -0.25, 0.042); var tl = p4.tree.sort(near); var pads = tl.concat(tl); var tg = null; var pad = null; var twig = null;
          if (own) {
            tg = this.pineTrunk(THREE, 8812); await rest(); var pp = this.pinePad(THREE, 1934); pad = pp.leaf; twig = pp.wood; await rest();
          } else {
            t = this.grow(layer, 'Pine Large', 8812, { gnarl: 1.35, sect: gpu.isAndroid ? 0.40 : 0.6, segm: 0.55, leafCnt: 1, leafSz: 1.45, force: bend }); tg = this.trunk(THREE, t.branchesMesh.geometry, true); await rest();
            t = this.grow(layer, 'Pine Small', 1934, { gnarl: 1.35, leafCnt: 125, leafSz: 1.45, force: bend }); pad = this.leaves(THREE, t.leavesMesh.geometry, (gpu.ownVeg ? 0.13 : 0.25) * kM, (gpu.ownVeg ? 2.05 : 1.58) * gM, { seed: 1934, mode: 'pad' }); await rest();
          }
          var G4 = { cfg: null, list: tl, trunk: this.inst(layer, set, tg, bark, tl, { kind: 2 }), leaf: this.inst(layer, set, pad, pineT, pads, { kind: 1, cut: gpu.ownVeg ? 0.32 : 0.44, trans: 0.5, flut: 0.035, snow: 1.0 }) };
          if (twig) { G4.twig = this.inst(layer, set, twig, bark, pads, { kind: 2 }); G4.twig.instanceMatrix = G4.leaf.instanceMatrix; }
          set.groups.push(G4);
          set.bushList = p4.bush.sort(near); set.bush = this.inst(layer, set, bushGeo, broadT, set.bushList, { kind: 1, cut: 0.34, trans: 0.9, flut: 0.045, snow: 0.9 });
          conT = pineT; // 原本は地形で木を隠さない (木の層を上に重ねるだけ) ため、見えない地形は置かない
        }
        this.placeStill(layer, spot, set);
        if (!gpu.ownVeg) this.dress(layer, set, bark, conT, broadT, spot);
        set.state = 'ready';
      } catch (e) {
        set.state = 'failed';
        iosDiag('写実植生の生成失敗 SPOT ' + spot, e);
      }
    },

    // PC: 原本と同じ標準マテリアル・影・雪・見えない地形へ仕立てる
    dress: function(layer, set, bark, conT, broadT, spot) {
      var THREE = layer.THREE; var R = layer.renderer; var S = this; var i = 0; var sun = layer.sunLight;
      var normalOf = function(tex, k) {
        var im = tex.image; var c = document.createElement('canvas'); c.width = 512; c.height = 512; var g = c.getContext('2d');
        g.fillStyle = 'rgb(128,128,255)'; g.fillRect(0, 0, 512, 512); g.drawImage(im, 0, 0, 512, 512);
        var id = g.getImageData(0, 0, 512, 512); var d = id.data; var L = new Float32Array(512 * 512); var x = 0; var y = 0; var o = 0;
        for (o = 0; o < L.length; o++) L[o] = (d[o * 4] * 0.3 + d[o * 4 + 1] * 0.59 + d[o * 4 + 2] * 0.11) / 255;
        for (y = 0; y < 512; y++) for (x = 0; x < 512; x++) { o = y * 512 + x; d[o * 4] = clampNum(128 + (L[o] - L[y * 512 + ((x + 1) & 511)]) * k, 0, 255); d[o * 4 + 1] = clampNum(128 + (L[o] - L[((y + 1) & 511) * 512 + x]) * k, 0, 255); d[o * 4 + 2] = 238; d[o * 4 + 3] = 255; }
        g.putImageData(id, 0, 0);
        var t = new THREE.CanvasTexture(c); t.wrapS = tex.wrapS; t.wrapT = tex.wrapT; t.repeat.copy(tex.repeat); return t;
      };
      var snowOf = function(tex) {
        var c = document.createElement('canvas'); c.width = 512; c.height = 512; var g = c.getContext('2d'); g.clearRect(0, 0, 512, 512); g.drawImage(tex.image, 0, 0, 512, 512);
        g.globalCompositeOperation = 'source-atop'; g.fillStyle = 'rgba(244,248,255,0.90)'; g.fillRect(0, 0, 512, 512);
        var t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
      };
      // 形は高さ1・幅1に縮めてあるため、実寸(幅6.5m・高さ18m)に戻した傾きで上向きの葉を選ぶ
      var RW = spot === 4 ? 12.5 : 6.5; var RH = spot === 4 ? 3.3 : 18.0;
      var cap = function(src, minNy, lift, grow) {
        var p = src.attributes.position; var n = src.attributes.normal; var u = src.attributes.uv; var ix = src.index; var P = new Array(); var N = new Array(); var U = new Array(); var t = 0; var k = 0;
        for (t = 0; t < ix.count; t += 3) {
          var q0 = ix.getX(t); var ry = n.getY(q0) / RH; var rh = Math.hypot(n.getX(q0) / RW, n.getZ(q0) / RW); var lf = Math.floor(q0 / 8);
          if (ry / Math.max(0.0001, Math.hypot(ry, rh)) < minNy + (S.hash(lf * 0.71, 4.4) - 0.5) * 0.9) continue;
          for (k = 0; k < 3; k++) { var v = ix.getX(t + k); P.push(p.getX(v) * grow, p.getY(v) + lift, p.getZ(v) * grow); N.push(n.getX(v) * 0.4, Math.max(0.75, n.getY(v)), n.getZ(v) * 0.4); U.push(u.getX(v), u.getY(v)); }
        }
        var g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(U, 2)); return g;
      };
      var barkN = normalOf(bark, 280); var conN = normalOf(conT, 320); var snowT = snowOf(conT);
      conT.anisotropy = 8; broadT.anisotropy = 8; bark.anisotropy = 8;
      for (i = 0; i < set.groups.length; i++) {
        var G = set.groups.at(i); var tm = G.trunk.material; var lm = G.leaf.material; var br = Boolean(G.cfg && G.cfg.broad);
        tm.normalMap = barkN; tm.normalScale.set(1.8, 1.8);
        lm.normalMap = conN; lm.normalScale.set(br ? 1.15 : (spot === 4 ? 1.25 : 1.45), br ? 1.15 : (spot === 4 ? 1.25 : 1.45));
        if (spot === 4) { G.leaf.castShadow = true; G.leaf.receiveShadow = true; }
        G.trunk.castShadow = true; G.trunk.receiveShadow = true; G.trunk.renderOrder = 1; G.leaf.renderOrder = 1;
        if (!br) {
          G.leafSnow = new THREE.InstancedMesh(cap(G.leaf.geometry, spot === 4 ? 0.24 : 0.42, spot === 4 ? 0.024 : 0.006, spot === 4 ? 1.04 : 1.02), new THREE.MeshLambertMaterial({ map: snowT, alphaTest: 0.30, side: THREE.DoubleSide }), G.leaf.count);
          G.leafSnow.instanceMatrix = G.leaf.instanceMatrix; G.leafSnow.frustumCulled = false; G.leafSnow.renderOrder = 1; G.leafSnow.visible = false; G.leafSnow.userData.real = { kind: 1 }; set.root.add(G.leafSnow);
        }
      }
      if (set.bush) { set.bush.receiveShadow = true; set.bush.renderOrder = 1; if (spot === 4) set.bush.castShadow = true; }
      for (i = 0; i < set.flora.length; i++) { set.flora.at(i).mesh.receiveShadow = true; set.flora.at(i).mesh.renderOrder = 1; }
      set.root.children.forEach(function(o) { if (o.userData.real && o.userData.real.kind === 4) o.renderOrder = -1; });
      R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFShadowMap;
      var sh = sun.shadow; sh.mapSize.set(2048, 2048); sh.camera.near = 2.0; sh.bias = -0.00035; sh.normalBias = 0.02; sh.autoUpdate = false;
    },

    // PC: 原本の時間帯・天候ライト (updateCedarForest)
    light: function(layer, set, env, w) {
      var c4 = env.spotIdx === 4; var tm = env.timeMode; var L = this.LIGHT[c4 ? 4 : 8].at(tm > 2.5 ? 3 : (tm > 1.5 ? 2 : (tm > 0.5 ? 1 : 0))); var sun = layer.sunLight; var hm = layer.hemiLight; var p = L.at(0);
      var sunK = w.storm ? (c4 ? 0.16 : 0.14) : (w.rain ? (c4 ? 0.34 : 0.32) : (w.fog ? (c4 ? 0.28 : 0.26) : (w.snow ? (c4 ? 0.46 : 0.42) : 1.0))); var hemK = (w.storm ? 0.42 : (w.rain ? 0.62 : (w.fog ? 0.72 : (w.snow ? 0.85 : 1.0)))) + (c4 && (w.storm || w.rain || w.fog || w.snow) ? 0.02 : 0.0); var bad = w.storm || w.rain; var night = tm > 2.5;
      if (!sun.target.parent) layer.scene.add(sun.target);
      if (this.sunSpot !== env.spotIdx) {
        // 影を落とす範囲をマップに合わせる (原本の値)
        this.sunSpot = env.spotIdx; var sc = sun.shadow.camera; sc.far = c4 ? 180.0 : 160.0; sc.left = c4 ? -56.0 : -48.0; sc.right = c4 ? 46.0 : 48.0; sc.top = c4 ? 52.0 : 48.0; sc.bottom = c4 ? -36.0 : -48.0; sc.updateProjectionMatrix(); sun.shadow.needsUpdate = true;
      }
      sun.castShadow = true; sun.position.set(p.at(0), p.at(1), p.at(2)); if (c4) sun.target.position.set(-18.0, 8.0, -56.0); else sun.target.position.set(-14.0, 2.0, -34.0); sun.color.setHex(L.at(1)); sun.intensity = L.at(2) * sunK;
      hm.color.setHex(!c4 && tm < 0.5 && bad ? 0x5c6e80 : L.at(3)); hm.groundColor.setHex(L.at(4)); hm.intensity = 1.0;
      var hi = L.at(5) * hemK; var ek = (c4 ? 0.85 : (night ? 0.22 : (bad ? 0.42 : 0.68))) * 3.1416; hm.color.setRGB(hm.color.r * hi + 0.24 * ek, hm.color.g * hi + 0.42 * ek, hm.color.b * hi + 0.68 * ek); hm.groundColor.setRGB(hm.groundColor.r * hi + 0.015 * ek, hm.groundColor.g * hi + 0.04 * ek, hm.groundColor.b * hi + 0.008 * ek);
      if (c4) { var f4 = layer.scene.fog; f4.color.setHex(w.fog && tm < 0.5 ? 0xb4bec6 : L.at(6)); f4.density = w.fog ? (night ? 0.018 : 0.020) : L.at(7); return; }
      // 魚は従来の明るさを保つ
      layer.schools.forEach(function(sc) { if (!sc.toned) { sc.toned = true; sc.inst.material.color.multiplyScalar(0.55); } });
      var f = layer.scene.fog; f.color.setHex(w.fog ? new Array(0xb4bec6, 0xa6b2bc, 0x8e7c7e, 0x0b131e).at(night ? 3 : (tm > 1.5 ? 2 : (tm > 0.5 ? 1 : 0))) : (bad && !night ? 0x46525e : L.at(6)));
      f.density = w.fog ? 0.026 : (w.storm ? 0.012 : (w.rain ? 0.0075 : (w.snow && !night ? 0.0085 : L.at(7))));
      layer.scene.environmentIntensity = night ? 0.22 : (bad ? 0.42 : 0.68);
    },
    // 影の有無は切り替えない (切替時に影の画像が破棄され、再入場で壊れるため)。影は描き直さないので他マップの負荷は増えない
    lightOff: function(layer) { this.sunSpot = -1; layer.sunLight.target.position.set(0, 0, 0); },

    placeStill: function(layer, spot, set) {
      var d = new layer.THREE.Object3D(); var i = 0; var k = 0;
      for (k = 0; k < set.flora.length; k++) {
        for (i = 0; i < set.flora.at(k).list.length; i++) { var f = set.flora.at(k).list.at(i); d.position.set(f.x, f.y, -f.z); d.rotation.set(0, f.rot, 0); d.scale.set(f.sc, f.sc, f.sc); d.updateMatrix(); set.flora.at(k).mesh.setMatrixAt(i, d.matrix); }
        set.flora.at(k).mesh.instanceMatrix.needsUpdate = true;
      }
      this.placeBush(layer, spot, set, 1.0);
    },
    placeBush: function(layer, spot, set, k) {
      if (!set.bush) return; var d = new layer.THREE.Object3D(); var i = 0;
      for (i = 0; i < set.bushList.length; i++) { var b = set.bushList.at(i); d.position.set(b.x, b.y + (spot === 4 && !gpu.isApple ? b.sy * 0.40 : 0.0), -b.z); d.rotation.set(0, b.rot, 0); d.scale.set(b.sx * k, b.sy * k, b.sx * k); d.updateMatrix(); set.bush.setMatrixAt(i, d.matrix); }
      set.bush.instanceMatrix.needsUpdate = true;
    },

    // 四季・時間帯・天候の色 (原本 updateCedarForest / updateStreamFlora / updateCliffTrees)
    paint: function(layer, spot, set, env, w) {
      var s = Math.round(Number(env.season) || 0); var tm = env.timeMode; var col = new layer.THREE.Color(); var i = 0; var g = 0;
      var wet = w.storm ? (spot === 4 ? 0.58 : 0.56) : (w.rain ? (spot === 4 ? 0.70 : 0.68) : 1.0);
      var dim = (tm > 2.5 ? (spot === 4 ? 0.22 : 0.26) : (tm > 1.5 ? (spot === 4 ? 0.78 : 0.82) : (tm > 0.5 ? (spot === 4 ? 0.85 : 0.88) : 1.0))) * wet;
      for (g = 0; g < set.groups.length; g++) {
        var G = set.groups.at(g); var c = G.cfg; var n = G.list.length;
        for (i = 0; i < n; i++) {
          var tr = G.list.at(i);
          if (spot === 8) {
            var base = s === 3 ? c.win : (s === 2 ? c.aut : c.leaf); var h = (this.fr(tr.seed * 2.71) - 0.5) * (c.broad && s === 2 ? 0.16 : 0.035);
            col.setHex(c.bark).multiplyScalar(dim * tr.shade * (gpu.ownVeg ? 4.2 : 1.4)); G.trunk.setColorAt(i, col);
            col.setRGB(Math.max(0.01, (base.at(0) + h) * tr.shade), Math.max(0.01, (base.at(1) + h * 0.4) * tr.shade), Math.max(0.01, (base.at(2) - h * 0.5) * tr.shade)).multiplyScalar(dim * (gpu.isApple ? (c.broad ? 2.4 : 2.7) : (c.broad ? 1.0 : (gpu.ownVeg ? 1.7 : 1.0)))); G.leaf.setColorAt(i, col);
          } else {
            // 専用レンダラー側は、原本の露出へ直した分だけ色を抑える
            if (gpu.ownVeg) col.setRGB(0.72, 0.48, 0.39).multiplyScalar(dim * tr.shade); else col.setHex(0x52301e).multiplyScalar(dim); G.trunk.setColorAt(i, col); if (G.twig) { G.twig.setColorAt(i, col); G.twig.setColorAt(n + i, col); }
            var tier = 0;
            for (tier = 0; tier < 2; tier++) {
              var k = tr.shade * (gpu.ownVeg || s !== 3 ? 0.85 + tier * 0.25 : 1.0) * (gpu.ownVeg ? 1.5 : 1.0);
              if (s === 3) col.setRGB(0.05 * k, 0.12 * k, 0.09 * k); else col.setRGB((gpu.ownVeg ? 0.030 : 0.020) * k, 0.088 * k, 0.040 * k);
              G.leaf.setColorAt(tier * n + i, col.multiplyScalar(dim));
            }
          }
        }
        G.trunk.instanceColor.needsUpdate = true; G.leaf.instanceColor.needsUpdate = true; if (G.twig) G.twig.instanceColor.needsUpdate = true;
        G.leaf.visible = !(c && c.broad && s === 3);
        if (G.leafSnow) G.leafSnow.visible = s === 3;
        if (!gpu.ownVeg && spot === 4) {
          G.leaf.material.emissive.setHex(0x061406); G.leaf.material.emissiveIntensity = 0.05; G.trunk.material.color.setHex(s === 3 ? 0x626a74 : 0x7c4a2e);
          if (G.leafSnow) G.leafSnow.material.color.setHex(tm > 2.5 ? 0x4a5c74 : (tm > 1.5 ? 0xffcaa8 : 0xf4f8ff));
        } else if (!gpu.ownVeg) {
          var ec = G.leaf.material; ec.emissive.setHex(tm > 2.5 ? 0x040c16 : (tm > 1.5 ? 0x261606 : (w.storm || w.rain ? 0x081806 : 0x14300a))); ec.emissiveIntensity = tm > 2.5 ? 0.06 : (tm > 1.5 ? 0.22 : (w.storm || w.rain ? 0.10 : 0.18));
          G.trunk.material.color.setHex(s === 3 ? 0x8a827c : 0xffffff);
        }
      }
      if (set.bush) {
        for (i = 0; i < set.bushList.length; i++) {
          var v = 0.86 + 0.28 * this.fr(set.bushList.at(i).seed * 7.7);
          if (spot === 4 && !gpu.ownVeg) { v = 1.0; if (s === 0) col.setRGB(0.22, 0.46, 0.12); else if (s === 2) col.setRGB(0.74, 0.28, 0.06); else if (s === 3) col.setRGB(0.76, 0.84, 0.92); else col.setRGB(0.09, 0.28, 0.08); }
          else if (s === 0) col.setRGB(0.26, 0.52, 0.14); else if (s === 2) col.setRGB(0.76, 0.34, 0.08); else if (s === 3) col.setRGB(0.22, 0.26, 0.20); else col.setRGB(0.16, 0.38, 0.11);
          set.bush.setColorAt(i, col.multiplyScalar(dim * v * (gpu.isApple ? (spot === 8 ? 2.4 : 1.9) : (spot === 4 && gpu.ownVeg ? 0.8 : 1.0))));
        }
        set.bush.instanceColor.needsUpdate = true; this.placeBush(layer, spot, set, s === 3 ? (spot === 4 ? (gpu.ownVeg ? 0.45 : 0.35) : 0.55) : 1.0);
      }
      var F = new Array(
        new Array(new Array(0.68, 0.88, 0.62), new Array(0.76, 0.56, 0.28), new Array(0.46, 0.42, 0.30)), new Array(new Array(0.92, 0.96, 0.90), new Array(0.72, 0.68, 0.54), new Array(0.55, 0.58, 0.52)),
        new Array(new Array(0.74, 0.92, 0.66), new Array(0.84, 0.64, 0.26), new Array(0.45, 0.38, 0.26)), new Array(new Array(0.66, 0.86, 0.58), new Array(0.80, 0.68, 0.34), new Array(0.54, 0.48, 0.34)));
      for (g = 0; g < set.flora.length; g++) {
        var fl = set.flora.at(g); var fc = F.at(fl.kind).at(s === 3 ? 2 : (s === 2 ? 1 : 0));
        for (i = 0; i < fl.list.length; i++) { col.setRGB(fc.at(0), fc.at(1), fc.at(2)).multiplyScalar(dim * (0.84 + 0.32 * this.fr(fl.list.at(i).rot * 5.3))); fl.mesh.setColorAt(i, col); }
        fl.mesh.instanceColor.needsUpdate = true; fl.mesh.visible = !(s === 3 && (fl.kind === 1 || fl.kind === 2));
      }
    },

    // 幹と樹冠の配置。SPOT 8 は1回だけ (揺れはシェーダー側)、SPOT 4 は傾いた幹と枝葉を同じ角度で揺らす
    sway: function(layer, spot, set, env) {
      var d = this.dummy || (this.dummy = new layer.THREE.Object3D()); var t = env.timeSec; var aw = Math.abs(env.windX); var g = 0; var i = 0; var tier = 0;
      if (spot === 8 && set.placed && gpu.ownVeg) return;
      var wA = clampNum(aw / 14.0, 0.04, 1.8); var sg = env.windX < 0 ? -1.0 : 1.0;
      set.placed = true;
      var wN = Math.min(1.0, aw / 18.0);
      for (g = 0; g < set.groups.length; g++) {
        var G = set.groups.at(g); var n = G.list.length;
        for (i = 0; i < n; i++) {
          var tr = G.list.at(i);
          if (spot === 8) {
            var H = tr.h * 1.65; var R = tr.r * 1.4;
            if (G.form) {
              // 自作の木: 原本の樹冠の幅と高さに合わせて拡大し、幹と葉を同じ行列で置く
              var wd = R * (1.82 + Math.min(0.40, Math.max(0.0, (tr.z - 16.0) * 0.016))) * 0.5 * G.cfg.tb * 0.80 / G.form.R;
              d.position.set(tr.x, tr.y, -tr.z); d.rotation.set(0.0, tr.rot, 0.0); d.scale.set(wd, H / G.form.H, wd); d.updateMatrix(); G.trunk.setMatrixAt(i, d.matrix); G.leaf.setMatrixAt(i, d.matrix);
              continue;
            }
            d.position.set(tr.x, tr.y, -tr.z); d.rotation.set(0.0, tr.rot, gpu.ownVeg ? 0.0 : -Math.atan2(sg * wA * 0.65 * (0.62 + 0.38 * Math.sin(t * (0.72 + wA * 0.45) + tr.seed * 1.35)) + Math.sin(t * 0.65 + tr.seed) * 0.18, tr.h), 'ZYX'); d.scale.set(R * 0.52 * tr.mul, H * 0.94, R * 0.52 * tr.mul); d.updateMatrix(); G.trunk.setMatrixAt(i, d.matrix);
            var vol = 1.82 + Math.min(0.40, Math.max(0.0, (tr.z - 16.0) * 0.016));
            d.position.set(tr.x, tr.y + H * 0.08, -tr.z); d.scale.set(R * vol, H * 0.92, R * vol); d.updateMatrix(); G.leaf.setMatrixAt(i, d.matrix);
          } else {
            var sw = Math.sin(t * (0.95 + wN * 1.1) + tr.seed * 6.0) * (0.012 + wN * 0.042);
            // 原本の幹は50m先で約5cmと細く消えるため、専用レンダラーでは太さを補正する。PCは原本の寸法・回転順のまま
            var tw = gpu.ownVeg ? 2.8 : 0.82; var od = gpu.ownVeg ? 'ZYX' : 'XYZ';
            d.position.set(tr.x, tr.y - tr.lift, -tr.z); d.rotation.set(0.04, tr.seed * 6.283, -tr.lean + sw, od); d.scale.set(tr.r * tw, tr.h * 0.86 + tr.lift, tr.r * tw); d.updateMatrix(); G.trunk.setMatrixAt(i, d.matrix);
            for (tier = 0; tier < 2; tier++) {
              var hf = tier === 0 ? 0.54 : 0.80; var ws = tier === 0 ? 2.45 : 1.75;
              d.position.set(tr.x + tr.lean * tr.h * hf + (tier === 0 ? -0.35 : 0.45) * (tr.lean >= 0 ? 1.0 : -1.0) + (gpu.ownVeg ? -sw * hf : sw * 0.3) * tr.h, tr.y + tr.h * hf, -tr.z + (tier - 0.5) * 0.4);
              d.scale.set(tr.r * ws, tr.h * (tier === 0 ? 0.34 : 0.30), tr.r * ws); d.updateMatrix(); G.leaf.setMatrixAt(tier * n + i, d.matrix);
            }
          }
        }
        G.trunk.instanceMatrix.needsUpdate = true; G.leaf.instanceMatrix.needsUpdate = true;
      }
      if (gpu.ownVeg || spot === 4) return; // 原本 SPOT 4 の低木は揺れない
      // PC: 低木と下草も原本どおり揺らす
      var am = Math.min(0.22, aw * 0.011); var k = 0; var wk = Math.round(env.season) === 3 ? 0.55 : 1.0;
      for (i = 0; i < set.bushList.length; i++) { var b = set.bushList.at(i); var s1 = Math.sin(t * 1.6 + b.seed) * am * 0.5; d.position.set(b.x, b.y, -b.z); d.rotation.set(s1 * 0.4, b.rot, s1, 'XYZ'); d.scale.set(b.sx * wk, b.sy * wk, b.sx * wk); d.updateMatrix(); set.bush.setMatrixAt(i, d.matrix); }
      if (set.bush) set.bush.instanceMatrix.needsUpdate = true;
      for (k = 0; k < set.flora.length; k++) {
        var fl = set.flora.at(k); if (!fl.mesh.visible) continue;
        for (i = 0; i < fl.list.length; i++) { var it = fl.list.at(i); var s2 = Math.sin(t * 2.1 + it.x + it.z) * am; d.position.set(it.x, it.y, -it.z); d.rotation.set(s2 * 0.6, it.rot, s2, 'XYZ'); d.scale.set(it.sc, it.sc, it.sc); d.updateMatrix(); fl.mesh.setMatrixAt(i, d.matrix); }
        fl.mesh.instanceMatrix.needsUpdate = true;
      }
    },

    // 原本の時間帯別ライト。[位置, 太陽色, 強さ, 空色, 地面色, 環境光, 霧色, 霧の濃さ]
    LIGHT: {
      4: new Array(
        new Array(new Array(28, 36, 42), 0xfff5e4, 2.75, 0x7cb0dc, 0x142616, 0.72, 0x76a2c4, 0.0034), new Array(new Array(34, 18, 44), 0xffc278, 2.65, 0x84aed8, 0x1a2c18, 1.12, 0x94aec4, 0.0038),
        new Array(new Array(-34, 15, 42), 0xff8a3c, 2.85, 0x6474a2, 0x1c1510, 0.98, 0x885648, 0.0040), new Array(new Array(-18, 26, 48), 0x7898ce, 0.55, 0x14243b, 0x061018, 0.58, 0x081220, 0.0038)),
      8: new Array(
        new Array(new Array(28, 34, 16), 0xfff6e6, 2.65, 0x8ec4ee, 0x1f3d28, 1.15, 0x76b8eb, 0.0012), new Array(new Array(22, 15, -56), 0xf5c28f, 2.45, 0x7ea8d4, 0x182a16, 1.05, 0x8ea8be, 0.0022),
        new Array(new Array(-24, 12, -56), 0xff8038, 2.65, 0x5e6e9c, 0x1a140e, 0.92, 0x7e4e44, 0.0024), new Array(new Array(-14, 28, -54), 0x6b84d1, 0.55, 0x162642, 0x061018, 0.56, 0x060e1a, 0.0022))
    },
    BOX: { 4: new Array(-56, 8, -134, 4, 46, -28), 8: new Array(-62, -1, -66, 32, 28, 0) },

    // updateAndRender から毎回呼ぶ。準備が済みしだい植物を加える
    step: function(layer, env) {
      var spot = env.spotIdx; if (!this.handles(spot)) return;
      var set = this.sets[spot];
      if (!set) { this.prepare(layer, spot); return; }
      var old = spot === 8 ? layer.spot8VegCache : null;
      if (set.state !== 'ready') return;
      if (old && !old.iosTrimmed) {
        // 旧・簡易樹木と旧遮蔽岩を外し、水しぶきだけ残す
        old.iosTrimmed = true;
        old.root.children.slice().forEach(function(o) { if (o !== old.sprayInst) old.root.remove(o); });
      }
      if (set.root.parent !== layer.vegGroup) layer.vegGroup.add(set.root);
      var w = { storm: env.thunder > 0.45, rain: env.rain > 0.35, fog: env.pureFog > 0.45, snow: env.snow > 0.45 };
      var key = Math.round(env.season) + '_' + (env.timeMode > 2.5 ? 3 : (env.timeMode > 1.5 ? 2 : (env.timeMode > 0.5 ? 1 : 0))) + '_' + (w.storm ? 's' : (w.rain ? 'r' : (w.fog ? 'f' : (w.snow ? 'n' : 'c'))));
      set.env = env; set.w = w;
      if (!gpu.ownVeg) {
        this.light(layer, set, env, w);
        if (set.leafLevel !== pace.level) { set.leafLevel = pace.level; set.root.children.forEach(function(o) { var R = o.userData.real; if (!R || R.kind !== 1) return; var cn = o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count; o.geometry.setDrawRange(0, Math.floor(cn * pace.of('leaf') / 12) * 12); }); }
      }
      if (set.key !== key) { set.key = key; this.paint(layer, spot, set, env, w); if (!gpu.ownVeg) layer.sunLight.shadow.needsUpdate = true; }
      if (env.threeTick !== false || !set.shown) this.sway(layer, spot, set, env);
      if (!gpu.ownVeg) set.shown = true;
    },

    // iosVeg.draw から呼ぶ。true:専用描画の準備完了 / false:まだ / null:専用描画なし
    ready: function(draws) {
      if (this.failed || !draws.some(function(d) { return d.mesh.userData.real; })) return null;
      var dev = iosVeg.dev; if (this.dev !== dev) { this.release(); this.dev = dev; }
      if (!this.pipeStarted) this.makePipes();
      if (!this.pipe) return false;
      if (this.buildKey !== iosVeg.key || this.instBuf !== iosVeg.inst) this.bindAll(draws);
      return true;
    },

    makePipes: function() {
      this.pipeStarted = true; var dev = this.dev; var self = this; var V = GPUShaderStage.VERTEX; var F = GPUShaderStage.FRAGMENT;
      this.bgl0 = dev.createBindGroupLayout({ entries: new Array(
        { binding: 0, visibility: V | F, buffer: { type: 'uniform' } }, { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: F, texture: { sampleType: 'float', viewDimension: '2d-array' } }, { binding: 3, visibility: F, sampler: { type: 'filtering' } }) });
      this.bgl1 = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: F, texture: { sampleType: 'depth' } }, { binding: 1, visibility: F, sampler: { type: 'comparison' } }) });
      var mod = dev.createShaderModule({ label: 'iosReal', code: IOS_REAL_WGSL_SRC });
      var at = new Array({ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }, { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x3' });
      Promise.all(new Array(
        dev.createRenderPipelineAsync({
          layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(this.bgl0, this.bgl1) }),
          vertex: { module: mod, entryPoint: 'vs_main', buffers: new Array({ arrayStride: 44, attributes: at }) },
          fragment: { module: mod, entryPoint: 'fs_main', targets: new Array({ format: 'rgba8unorm-srgb' }) },
          primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' } }),
        dev.createRenderPipelineAsync({
          layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(this.bgl0) }),
          vertex: { module: mod, entryPoint: 'vs_shadow', buffers: new Array({ arrayStride: 44, attributes: new Array(at.at(0), at.at(2)) }) },
          fragment: { module: mod, entryPoint: 'fs_shadow', targets: new Array() },
          primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { format: 'depth16unorm', depthWriteEnabled: true, depthCompare: 'less', depthBias: 1, depthBiasSlopeScale: 1.5 } })
      )).then(function(ps) {
        if (self.dev === dev) { self.pipe = ps.at(0); self.pipeShadow = ps.at(1); }
      }).catch(function(err) {
        if (self.dev !== dev) return;
        self.failed = true; // 以後は従来シェーダーで同じ植物を描く
        iosDiag('写実植生 pipeline失敗', err);
      });
    },

    bindAll: function(draws) {
      this.release(true); var dev = this.dev; var maps = new Array(); var i = 0;
      for (i = 0; i < draws.length; i++) {
        var me = draws.at(i).mesh; if (!me.userData.real) continue; var mp = me.material.map;
        if (mp && maps.indexOf(mp) < 0) maps.push(mp); me.userData.real.lay = mp ? maps.indexOf(mp) : -1;
      }
      this.texArr = dev.createTexture({ label: 'iosRealTex', size: { width: this.TS, height: this.TS, depthOrArrayLayers: Math.max(2, maps.length) }, mipLevelCount: 9, format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      for (i = 0; i < maps.length; i++) iosVeg.upload(this.texArr, iosVeg.readImage.call(this, maps.at(i).image), this.TS, this.TS, i, 9);
      this.shadowTex = dev.createTexture({ label: 'iosRealShadow', size: { width: this.SM, height: this.SM }, format: 'depth16unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
      this.ubuf = dev.createBuffer({ label: 'iosRealU', size: this.uData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.bind0 = dev.createBindGroup({ layout: this.bgl0, entries: new Array(
        { binding: 0, resource: { buffer: this.ubuf } }, { binding: 1, resource: { buffer: iosVeg.inst } }, { binding: 2, resource: this.texArr.createView({ dimension: '2d-array' }) },
        { binding: 3, resource: dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' }) }) });
      this.bind1 = dev.createBindGroup({ layout: this.bgl1, entries: new Array(
        { binding: 0, resource: this.shadowTex.createView() }, { binding: 1, resource: dev.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' }) }) });
      this.buildKey = iosVeg.key; this.instBuf = iosVeg.inst;
    },

    write: function(layer, camera, draws) {
      var spot = layer.activeSpot; var set = this.sets[spot]; if (!set || !set.env) return;
      var env = set.env; var w = set.w; var F = this.uData; var THREE = layer.THREE; var i = 0; var r = 0; var c = 0;
      var tm = env.timeMode; var L = this.LIGHT[spot].at(tm > 2.5 ? 3 : (tm > 1.5 ? 2 : (tm > 0.5 ? 1 : 0)));
      var put = function(o, a, b, cc, d) { F[o] = a; F[o + 1] = b; F[o + 2] = cc; F[o + 3] = d; };
      for (i = 0; i < 16; i++) F[i] = iosVeg.uData[i];
      // 太陽から見た正射影 (全ての木が入る箱)
      var p = L.at(0); var ln = Math.hypot(p.at(0), p.at(1), p.at(2)); var lx = p.at(0) / ln; var ly = p.at(1) / ln; var lz = p.at(2) / ln;
      var rl = Math.hypot(lz, lx); var rx = lz / rl; var rz = -lx / rl; var ux = ly * rz; var uy = lz * rx - lx * rz; var uz = -ly * rx;
      var B = this.BOX[spot]; var mn = new Array(1e9, 1e9, 1e9); var mx = new Array(-1e9, -1e9, -1e9);
      for (i = 0; i < 8; i++) {
        var X = B.at((i & 1) ? 3 : 0); var Y = B.at((i & 2) ? 4 : 1); var Z = B.at((i & 4) ? 5 : 2);
        var q = new Array(X * rx + Z * rz, X * ux + Y * uy + Z * uz, -(X * lx + Y * ly + Z * lz));
        for (c = 0; c < 3; c++) { mn[c] = Math.min(mn.at(c), q.at(c)); mx[c] = Math.max(mx.at(c), q.at(c)); }
      }
      var sx = 2.0 / (mx.at(0) - mn.at(0)); var sy = 2.0 / (mx.at(1) - mn.at(1)); var sz = 1.0 / (mx.at(2) - mn.at(2));
      put(16, rx * sx, ux * sy, -lx * sz, 0); put(20, 0, uy * sy, -ly * sz, 0); put(24, rz * sx, uz * sy, -lz * sz, 0);
      put(28, -mn.at(0) * sx - 1.0, -mn.at(1) * sy - 1.0, -mn.at(2) * sz, 1);
      var sunK = w.storm ? (spot === 4 ? 0.16 : 0.14) : (w.rain ? 0.33 : (w.fog ? 0.27 : (w.snow ? 0.44 : 1.0))); var hemK = w.storm ? 0.43 : (w.rain ? 0.63 : (w.fog ? 0.73 : (w.snow ? 0.86 : 1.0)));
      var col = new THREE.Color(); var bad = w.storm || w.rain; var night = tm > 2.5; var winter = Math.round(env.season) === 3;
      put(32, camera.position.x, camera.position.y, camera.position.z, env.timeSec);
      put(36, lx, ly, lz, sz);
      col.setHex(L.at(1)); put(40, col.r * L.at(2) * sunK, col.g * L.at(2) * sunK, col.b * L.at(2) * sunK, bad ? 1.0 : 0.0);
      col.setHex(spot === 8 && tm < 0.5 && bad ? 0x5c6e80 : L.at(3)); var hi = L.at(5) * hemK; put(44, col.r * hi, col.g * hi, col.b * hi, night ? 0.24 : (bad ? 0.36 : 0.58));
      col.setHex(L.at(4)); put(48, col.r * hi, col.g * hi, col.b * hi, winter ? 1.0 : 0.0);
      var fogHex = new Array(0xb4bec6, 0xa6b2bc, 0x8e7c7e, 0x0b131e).at(night ? 3 : (tm > 1.5 ? 2 : (tm > 0.5 ? 1 : 0)));
      col.setHex(w.fog ? fogHex : (bad && !night ? 0x46525e : L.at(6))); put(52, col.r, col.g, col.b, w.fog ? 0.022 : (w.storm ? 0.010 : (w.rain ? 0.0065 : (w.snow ? 0.0070 : L.at(7)))));
      // 薄曇り・荒天では地面の影を淡くする
      var shd = (night ? 0.26 : 0.56) * Math.sqrt(sunK) * (1.0 - 0.8 * clampNum(Number(env.badSky) || 0.0, 0.0, 1.0));
      put(56, clampNum(Math.abs(env.windX) / 9.0, 0.12, 1.6), shd, env.preset.waterLevelY, spot === 8 ? 2.35 : 2.18);
      put(60, spot === 8 ? 0.82 : 0.697, 1.0 / this.SM, spot === 8 && !winter ? 0.55 : 0.0, night ? 0.30 : 1.0);
      put(64, clampNum(Math.abs(env.windX) / 14.0, 0.04, 1.8), env.windX < 0 ? -1.0 : 1.0, gpu.isAndroid ? 1.45 : 1.12, gpu.isAndroid ? 0.10 : 0.0);
      for (i = 0; i < draws.length; i++) {
        var d = draws.at(i); var R = d.mesh.userData.real; if (!R) continue; var m = d.mesh.material; var o = 68 + d.mat * 12;
        put(o, m.color.r, m.color.g, m.color.b, R.trans);
        put(o + 4, R.sway, R.tall ? R.tall : (R.kind === 2 ? 1.0 / 0.94 : 1.0 / 0.92), (R.tall || R.kind === 2) ? 0.0 : 0.08, m.alphaTest || 0.0);
        put(o + 8, R.lay, R.kind, R.flut, R.snow);
      }
      this.dev.queue.writeBuffer(this.ubuf, 0, F);
      set.shown = true;
    },

    // 描画が重くて画質の上限が「標準」になった端末だけ、葉の枚数を6割にする
    leafCount: function(d, spot) {
      if (d.mesh.userData.real.kind !== 1) return d.idx;
      var f = spot === 8 || spot === 4 ? pace.of('leaf') : ((iosQ.forcedLow || iosQ.capOf(spot) === 0) ? 0.6 : 1.0);
      return f < 1.0 ? Math.floor(d.idx * f / 12) * 12 : d.idx;
    },

    // 影の下書きは、季節・時間帯・天候が変わった時だけ描き直す
    shadowPass: function(enc, layer, draws) {
      var set = this.sets[layer.activeSpot]; var key = this.buildKey + '|' + (set ? set.key : ''); if (this.shadowKey === key) return;
      this.shadowKey = key; var i = 0;
      var ps = enc.beginRenderPass({ colorAttachments: new Array(), depthStencilAttachment: { view: this.shadowTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      ps.setPipeline(this.pipeShadow); ps.setBindGroup(0, this.bind0); ps.setVertexBuffer(0, iosVeg.vbuf); ps.setIndexBuffer(iosVeg.ibuf, 'uint32');
      for (i = 0; i < draws.length; i++) {
        var d = draws.at(i); var R = d.mesh.userData.real;
        if (!R || !d.mesh.visible || R.kind > 2) continue;
        ps.drawIndexed(d.idx, d.count, d.firstIndex, d.base, d.first);
      }
      ps.end();
    }
  };

  /* ==========================================================================
   * 8-C. iOS系専用 高画質モード (低→中→高を自動調整)。PC/Androidは不使用。
   * ========================================================================== */
  var iosQ = {
    TIERS: new Array(
      { name: '標準', dpr: 1.15, out: 768 * 432, bg: 448 * 252, bg8: 512 * 288, ss: 1.4 },
      { name: '中', dpr: 1.6, out: 1024 * 576, bg: 640 * 360, bg8: 768 * 432, ss: 1.25 },
      { name: '高', dpr: 2.0, out: 1280 * 720, bg: 800 * 450, bg8: 1024 * 576, ss: 1.15 }
    ),
    tier: 0, spot: -1, caps: {}, forcedLow: false,
    winStart: 0, calls: 0, frames: 0, latSum: 0, latN: 0, settleUntil: 0, goodWins: 0,
    maxTier: function() { return /iPhone|iPod|Android/i.test(String(navigator.userAgent)) ? 1 : 2; },
    get: function() { return this.TIERS.at(this.tier); },
    capOf: function(spot) { var c = this.caps[spot]; return Math.min(this.maxTier(), c === undefined ? 2 : c); },
    restart: function(now, wait) {
      this.winStart = now + wait; this.settleUntil = now + wait;
      this.calls = 0; this.frames = 0; this.latSum = 0; this.latN = 0;
    },
    setTier: function(t, now) {
      if (t === this.tier) return;
      this.tier = t;
      this.goodWins = 0;
      bootGuard.noteQuality(t > 0);
      this.restart(now, 1200);
    },
    lat: function(ms) { if (performance.now() > this.settleUntil) { this.latSum += ms; this.latN++; } },
    painted: function() { if (performance.now() > this.settleUntil) this.frames++; },
    // 毎回の描画要求で呼ぶ。標準画質で安定を確認してから1段ずつ上げ、重ければ下げてそのマップの上限にする
    step: function(spot, busy) {
      var now = performance.now();
      if (this.spot !== spot) { this.spot = spot; this.goodWins = 0; this.restart(now, 1500); if (this.tier > this.capOf(spot)) this.setTier(this.capOf(spot), now); }
      if (busy) { this.restart(now, 800); this.goodWins = 0; return; }
      if (now < this.settleUntil) return;
      this.calls++;
      var span = now - this.winStart;
      if (span < 2000) return;
      var callFps = this.calls * 1000 / span; var fps = this.frames * 1000 / span;
      var lat = this.latN > 0 ? this.latSum / this.latN : 0;
      this.restart(now, 0);
      // 画面切替直後など呼び出し自体が少ない区間は判定しない
      if (callFps < 8) return;
      if (this.tier > 0 && (fps < 26 || lat > 60)) {
        this.caps[spot] = this.tier - 1;
        this.setTier(this.tier - 1, now);
        return;
      }
      if (!this.forcedLow && pace.level === 0 && this.tier < this.capOf(spot) && fps >= 28 && fps > callFps * 0.85 && lat < 26) {
        this.goodWins++;
        if (this.goodWins >= 2) this.setTier(this.tier + 1, now);
      } else this.goodWins = 0;
    }
  };

  // PC の SPOT 0 / 4 / 6 / 8 専用: 余裕がある時だけ背景の解像度を1段ずつ上げ、重ければ戻す (最低でも従来の解像度)
  var abyssQ = {
    level: 0, cap: 2, on: false, start: 0, sum: 0, n: 0, good: 0,
    px: function(mobile) { return (mobile ? new Array(448 * 252, 576 * 324, 704 * 396) : new Array(800 * 450, 1024 * 576, 1280 * 720)).at(this.level); },
    spot: -1,
    leave: function() { this.on = false; },
    reset: function(now, wait) { this.start = now + wait; this.sum = 0; this.n = 0; },
    lat: function(ms) { if (this.on && performance.now() > this.start) { this.sum += ms; this.n++; } },
    step: function(mobile, busy, spot) {
      var now = performance.now();
      if (this.spot !== spot) { this.spot = spot; this.level = 0; this.cap = 2; this.on = false; }
      if (pace.level > 0) { this.level = 0; this.cap = 0; }
      if (!this.on) { this.on = true; this.good = 0; this.reset(now, 2000); return; }
      if (busy) { this.reset(now, 1000); this.good = 0; return; }
      if (now - this.start < 2000) return;
      var avg = this.n > 0 ? this.sum / this.n : 0; var enough = this.n >= 24; this.reset(now, 0);
      if (!enough && this.level === 0) return;
      if (this.level > 0 && (!enough || avg > (mobile ? 34 : 24))) { this.level--; this.cap = this.level; this.good = 0; this.reset(now, 1200); return; }
      if (enough && this.level < this.cap && avg < (mobile ? 16 : 10)) { this.good++; if (this.good >= 2) { this.level++; this.good = 0; this.reset(now, 1200); } } else this.good = 0;
    }
  };

  // iOS系のみ: 失敗内容を画面下に表示 (ダブルタップで閉じる)
  var iosDiagSeen = new Set();
  function iosDiag(stage, msg) {
    var txt = String(msg && msg.message ? msg.message : msg);
    console.error('[NogaminWebGPU] ' + stage + ':', txt);
    dbg.err(stage, txt);
    if (!gpu.ownVeg || iosDiagSeen.has(stage) || iosDiagSeen.size >= 4) return;
    iosDiagSeen.add(stage);
    try {
      var box = document.getElementById('nogaminGpuDiag');
      if (!box) {
        box = document.createElement('div');
        box.id = 'nogaminGpuDiag';
        box.style.cssText = 'position:fixed;left:6px;right:6px;bottom:6px;max-height:34vh;overflow:auto;z-index:99999;background:rgba(20,8,8,0.92);color:#ffd9d0;border:1px solid #f87171;border-radius:8px;padding:8px;font:11px/1.45 monospace;white-space:pre-wrap;word-break:break-all;';
        box.addEventListener('dblclick', function() { box.remove(); });
        box.textContent = '【描画診断 第20弾 ' + PROFILES[gpu.profile].name + '】この画面を撮影して送ってください (ダブルタップで閉じる)\n' + String(navigator.userAgent).slice(-90) + '\n';
        document.body.appendChild(box);
      }
      box.textContent += '\n■ ' + stage + '\n' + txt.slice(0, 700) + '\n';
    } catch (e) {}
  }

  /* ==========================================================================
   * 9-B. SPOT 8 地形・岩の距離画像 (全機種共通)
   *      地面と巨岩4個を立体の網目にして、カメラからの距離をGPUに直接描かせる。
   *      背景シェーダーは1画素最大76歩の探索をやめ、この距離を読むだけで済む。
   *      視点が動かない間は描き直さない。使えない時は従来の探索へ自動で戻る。
   * ========================================================================== */
  var ABYSS_GEO_WGSL_SRC =
    UNIFORM_STRUCT_WGSL +
    '@group(0) @binding(0) var<uniform> u: Uniforms;' +
    'struct GOut { @builtin(position) pos: vec4<f32>, @location(0) wpos: vec3<f32>, @location(1) @interpolate(flat) mat: f32 };' +
    '@vertex fn vs_geo(@location(0) p: vec4<f32>) -> GOut {' +
      'let r = p.xyz - u.u_camPosFov.xyz; let cy = cos(u.u_camAim.x); let sy = sin(u.u_camAim.x);' +
      'let vx = r.x * cy - r.z * sy; let vz = r.x * sy + r.z * cy;' +
      'let fov = u.u_camPosFov.w; let asp = u.u_res.x / max(u.u_res.y, 1.0);' +
      'var o: GOut; o.pos = vec4<f32>(vx / (fov * asp), (r.y - u.u_camAim.y * vz) / fov, (vz - 0.5) * 1.00125156, vz);' +
      'o.wpos = p.xyz; o.mat = p.w; return o;' +
    '}' +
    '@fragment fn fs_geo(i: GOut) -> @location(0) vec4<f32> {' +
      'let d = i.wpos - u.u_camPosFov.xyz; let t = length(d);' +
      'if (t < select(2.2, 7.2, d.y > -0.05 * t) || t > 175.0) { discard; }' + // 従来の探索開始・終了距離と同じ
      'if (i.wpos.y < -0.05) { return vec4<f32>(0.0); }' + // 水面下は水の描画に任せる
      'return vec4<f32>(select(t, -t, i.mat > 2.5), 0.0, 0.0, 0.0);' + // 正:地面 / 負:巨岩 / 0:なし
    '}';

  var abyssGeo = {
    dev: null, bgl: null, bglU: null, layout: null, pipe: null, started: false, failed: false,
    vbuf: null, ibuf: null, count: 0, tex: null, depth: null, view: null, dummy: null, bind: null, bindDummy: null, bindU: null, size: '', key: '',
    mesh: null, rock: null, rockTex: null, bglSt: null, layoutSt: null, pipeSt: null, stTex: new Array(), stViews: null, stBind: null, stDummy: null, stKey: '', stNext: '',
    dropStatic: function() { this.stTex.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.stTex = new Array(); this.stViews = null; this.stBind = null; this.stKey = ''; this.stNext = ''; },

    // initWebGpuCore から呼ぶ。SPOT 8 だけ距離画像用の bind group(1) を持つ
    setup: function(dev, mainBgl) {
      this.release();
      this.dev = dev;
      var F = GPUShaderStage.FRAGMENT; var uf = { sampleType: 'unfilterable-float' };
      this.bgl = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: F, texture: uf }, { binding: 1, visibility: F, texture: { sampleType: 'float' } }) });
      this.bglSt = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: F, texture: uf }, { binding: 1, visibility: F, texture: uf }, { binding: 2, visibility: F, texture: uf }) });
      this.layout = dev.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl, this.bgl, this.bglSt) });
      this.layoutSt = dev.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl, this.bgl) });
      this.dummy = dev.createTexture({ label: 'abyssGeoDummy', size: { width: 1, height: 1 }, format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
      this.rockTex = dev.createTexture({ label: 'abyssRock1', size: { width: 1, height: 1 }, format: 'rg8unorm', usage: GPUTextureUsage.TEXTURE_BINDING });
      this.bindDummy = this.bind1(this.dummy.createView());
      this.stDummy = this.bindSt(new Array(this.dummy.createView(), this.dummy.createView(), this.dummy.createView()));
      return this.layout;
    },

    bind1: function(view) {
      return this.dev.createBindGroup({ layout: this.bgl, entries: new Array({ binding: 0, resource: view }, { binding: 1, resource: this.rockTex.createView() }) });
    },
    bindSt: function(v) {
      return this.dev.createBindGroup({ layout: this.bglSt, entries: new Array({ binding: 0, resource: v.at(0) }, { binding: 1, resource: v.at(1) }, { binding: 2, resource: v.at(2) }) });
    },

    // 水面の高さ(0.15m)での岩までの距離を約11cm間隔の画像にする (範囲: x -39.5〜17.5 / z 11.5〜44.5)
    buildRock: function() {
      if (this.rock) return this.rock;
      var W = 512; var H = 296; var out = new Uint8Array(W * H * 2); var R = iosReal.ROCKS8; var cut = new Array(28.0, 52.0, 76.0, 58.0); var old = iosReal.nk; iosReal.nk = 0.0009765625; var i = 0; var j = 0; var k = 0;
      for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
        var x = -39.5 + (i + 0.5) / W * 57.0; var z = 11.5 + (j + 0.5) / H * 33.0; var d = 8.0;
        for (k = 0; k < R.length; k++) {
          var r = R.at(k); var dx = x - r.cx; var dy = 0.15 - r.cy; var dz = z - r.cz; if (dx * dx + dy * dy + dz * dz >= cut.at(k)) continue;
          var l = Math.hypot(dx / r.rx, dy / r.ry, dz / r.rz); var m = Math.min(r.rx, r.ry, r.rz);
          if (l > 1.55) { d = Math.min(d, (l - 1.2) * m); continue; }
          var crack = Math.pow(Math.max(0.0, 1.0 - Math.abs(iosReal.noise(x * 1.4 + 0.165 + r.seed, z * 1.4 + 0.165 + r.seed, 0) * 2.0 - 1.0)), 6.0) * 0.06;
          d = Math.min(d, (l - 1.0 - iosReal.fbm(x * 0.45 + r.seed, z * 0.45 + r.seed * 1.9) * 0.22 + crack) * m * 0.74);
        }
        var q = clampNum(Math.round((d + 2.0) / 10.0 * 65535.0), 0, 65535); var o = (j * W + i) * 2; out[o] = q >> 8; out[o + 1] = q & 255;
      }
      iosReal.nk = old; this.rock = { px: out, w: W, h: H }; return this.rock;
    },

    // 動かない部分 (地面・巨岩・遠い山) の色を保存するパイプライン。背景シェーダーと同じソースを使う
    makeStatic: function(mod) {
      var dev = this.dev; var self = this; var t = { format: 'rgba16float' };
      dev.createRenderPipelineAsync({
        layout: this.layoutSt, vertex: { module: mod, entryPoint: 'vs_main' },
        fragment: { module: mod, entryPoint: 'fs_static', targets: new Array(t, t, t) }, primitive: { topology: 'triangle-list' }
      }).then(function(p) { if (self.dev === dev) self.pipeSt = p; }).catch(function(err) {
        if (self.dev === dev) iosDiag('SPOT 8 保存画像 pipeline失敗 (毎回計算で続行)', err);
      });
    },

    release: function() {
      this.dropStatic(); this.pipeSt = null; this.bglSt = null; this.layoutSt = null; this.stDummy = null;
      var names = new Array('vbuf', 'ibuf', 'tex', 'depth', 'dummy', 'rockTex'); var i = 0;
      for (i = 0; i < names.length; i++) { var o = this[names.at(i)]; if (o) { try { o.destroy(); } catch (e) {} } this[names.at(i)] = null; }
      this.dev = null; this.bgl = null; this.layout = null; this.pipe = null; this.started = false; this.failed = false;
      this.view = null; this.bind = null; this.bindDummy = null; this.bindU = null; this.size = ''; this.key = '';
    },

    // 地面: ベイク画像の格子に合わせた網目 / 巨岩: 背景の sdRiverBoulder と同じ凹凸の球
    buildMesh: function() {
      if (this.mesh) return this.mesh;
      var b = bakeMgr.getSpotBakeBytes(8); var N = BAKE_SIZE; var P = new Array(); var I = new Array(); var i = 0; var j = 0; var k = 0;
      var cols = new Array(); var rows = new Array();
      cols.push({ x: -210.0, t: 0 }); for (i = 0; i < N; i += 2) { var s = ((i + 0.5) / N) * 2.0 - 1.0; cols.push({ x: 30.0 * s / (1.0 - 0.8 * Math.abs(s)), t: i }); } cols.push({ x: 210.0, t: N - 1 });
      rows.push({ z: -190.0, t: 0 }); for (j = 0; j < N; j += 2) { var v = (j + 0.5) / N; rows.push({ z: -10.0 + v * v * 180.0, t: j }); } rows.push({ z: 170.0, t: N - 1 });
      var W = cols.length;
      for (j = 0; j < rows.length; j++) for (i = 0; i < W; i++) {
        var o = (rows.at(j).t * N + cols.at(i).t) * 4;
        P.push(cols.at(i).x, (b[o] * 256 + b[o + 1]) / 65535.0 * 40.0 - 6.0, rows.at(j).z, 1.0);
      }
      for (j = 0; j < rows.length - 1; j++) for (i = 0; i < W - 1; i++) {
        var a = j * W + i; var y = Math.max(P[a * 4 + 1], P[a * 4 + 5], P[(a + W) * 4 + 1], P[(a + W) * 4 + 5]);
        if (y > -0.30) I.push(a, a + 1, a + W, a + 1, a + W + 1, a + W);
      }
      var R = iosReal.ROCKS8; var old = iosReal.nk; iosReal.nk = 0.0009765625;
      for (k = 0; k < R.length; k++) {
        var r = R.at(k); var base = P.length / 4; var LA = 40; var LO = 64;
        for (j = 0; j <= LA; j++) for (i = 0; i <= LO; i++) {
          var th = j / LA * Math.PI; var ph = i / LO * Math.PI * 2.0; var nx = Math.sin(th) * Math.cos(ph); var ny = Math.cos(th); var nz = Math.sin(th) * Math.sin(ph); var q = 1.1; var it = 0;
          for (it = 0; it < 6; it++) {
            var px = r.cx + nx * r.rx * q; var py = r.cy + ny * r.ry * q; var pz = r.cz + nz * r.rz * q;
            var wear = iosReal.fbm(px * 0.45 + r.seed, pz * 0.45 + r.seed * 1.9) * 0.22;
            var crack = Math.pow(Math.max(0.0, 1.0 - Math.abs(iosReal.noise(px * 1.4 + py * 1.1 + r.seed, pz * 1.4 + py * 1.1 + r.seed, 0) * 2.0 - 1.0)), 6.0) * 0.06;
            q = mixNum(q, 1.0 + wear - crack, 0.7);
          }
          P.push(r.cx + nx * r.rx * q, r.cy + ny * r.ry * q, r.cz + nz * r.rz * q, 3.0);
          if (j < LA && i < LO) { var c = base + j * (LO + 1) + i; I.push(c, c + 1, c + LO + 1, c + 1, c + LO + 2, c + LO + 1); }
        }
      }
      iosReal.nk = old;
      this.mesh = { v: new Float32Array(P), i: new Uint32Array(I) };
      return this.mesh;
    },

    start: function() {
      this.started = true; var dev = this.dev; var self = this;
      try {
        var m = this.buildMesh();
        this.vbuf = dev.createBuffer({ label: 'abyssGeoV', size: m.v.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        this.ibuf = dev.createBuffer({ label: 'abyssGeoI', size: m.i.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(this.vbuf, 0, m.v); dev.queue.writeBuffer(this.ibuf, 0, m.i); this.count = m.i.length;
        var rk = this.buildRock(); this.rockTex.destroy();
        this.rockTex = dev.createTexture({ label: 'abyssRock', size: { width: rk.w, height: rk.h }, format: 'rg8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        dev.queue.writeTexture({ texture: this.rockTex }, rk.px, { bytesPerRow: rk.w * 2, rowsPerImage: rk.h }, { width: rk.w, height: rk.h });
        this.bindDummy = this.bind1(this.dummy.createView());
        this.bglU = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }) });
        this.bindU = dev.createBindGroup({ layout: this.bglU, entries: new Array({ binding: 0, resource: { buffer: gpu.uniformBuf } }) });
        var mod = dev.createShaderModule({ label: 'abyssGeo', code: ABYSS_GEO_WGSL_SRC });
        dev.createRenderPipelineAsync({
          layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(this.bglU) }),
          vertex: { module: mod, entryPoint: 'vs_geo', buffers: new Array({ arrayStride: 16, attributes: new Array({ shaderLocation: 0, offset: 0, format: 'float32x4' }) }) },
          fragment: { module: mod, entryPoint: 'fs_geo', targets: new Array({ format: 'r32float' }) },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
          depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
        }).then(function(p) { if (self.dev === dev) self.pipe = p; }).catch(function(err) {
          if (self.dev !== dev) return;
          self.failed = true;
          iosDiag('SPOT 8 距離画像 pipeline失敗 (従来の探索で続行)', err);
        });
      } catch (e) {
        this.failed = true;
        iosDiag('SPOT 8 距離画像の準備失敗 (従来の探索で続行)', e);
      }
    },

    // 背景を描く直前に呼ぶ。使う bind group(1) を返す
    pass: function(enc, w, h, env) {
      if (!this.started) this.start();
      if (this.failed || !this.pipe) return this.bindDummy;
      var size = w + 'x' + h;
      if (this.size !== size) {
        if (this.tex) this.tex.destroy();
        if (this.depth) this.depth.destroy();
        // 1x1 は「距離画像なし」の合図なので、極小時も2px以上にする
        this.tex = this.dev.createTexture({ label: 'abyssGeoTex', size: { width: Math.max(2, w), height: Math.max(1, h) }, format: 'r32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
        this.depth = this.dev.createTexture({ label: 'abyssGeoDepth', size: { width: Math.max(2, w), height: Math.max(1, h) }, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this.view = this.tex.createView();
        this.bind = this.bind1(this.view);
        this.dropStatic();
        this.size = size; this.key = '';
      }
      var key = new Array(env.camX, env.camY, env.camZ, env.camPanYaw, env.basePitch, env.fovScale, gpu.rtW, gpu.rtH).join('_');
      if (this.key !== key) {
        this.key = key;
        var p = enc.beginRenderPass({
          colorAttachments: new Array({ view: this.view, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }),
          depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'discard' }
        });
        p.setPipeline(this.pipe); p.setBindGroup(0, this.bindU); p.setVertexBuffer(0, this.vbuf); p.setIndexBuffer(this.ibuf, 'uint32');
        p.drawIndexed(this.count); p.end();
      }
      this.staticPass(enc, w, h, key);
      return this.bind;
    },

    // 視点・季節・時間帯・天候・水位が前回と同じなら、保存済みの絵をそのまま使う
    staticPass: function(enc, w, h, camKey) {
      if (!this.pipeSt) return;
      var f = bakeMgr.uData; var i = 0; var v = new Array(camKey);
      for (i = 3; i < 19; i++) if (i !== 5 && i !== 6 && i !== 7 && i !== 11 && i !== 17) v.push(f[i].toFixed(2)); // 波・時間帯・月・季節・天候
      for (i = 76; i < 83; i++) v.push(f[i].toFixed(3)); // 空の基本色
      var key = v.join('_');
      if (this.stKey === key) return;
      if (this.stNext !== key) {
        // 動かしている最中は保存せず直接計算する (保存と表示の二重計算を避ける)
        this.stNext = key; this.stKey = ''; return;
      }
      if (this.stTex.length === 0) {
        for (i = 0; i < 3; i++) this.stTex.push(this.dev.createTexture({ label: 'abyssStatic' + i, size: { width: Math.max(2, w), height: Math.max(1, h) }, format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
        this.stViews = this.stTex.map(function(t) { return t.createView(); }); this.stBind = this.bindSt(this.stViews);
      }
      var at = this.stViews.map(function(vw) { return { view: vw, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }; });
      var p = enc.beginRenderPass({ colorAttachments: at });
      p.setPipeline(this.pipeSt); p.setBindGroup(0, gpu.mainBindGroup); p.setBindGroup(1, this.bind); p.draw(6); p.end();
      this.stKey = key;
    },
    staticBind: function() { return this.stKey !== '' && this.stBind ? this.stBind : this.stDummy; }
  };

  /* ==========================================================================
   * 9-D. SPOT 0 防波堤・テトラの保存画像 (全機種共通)
   *      防波堤とテトラは動かないので、距離・向き・材質・陰影を1度だけ計算して保存し、
   *      視点や時間帯が変わるまで使い回す。水と空だけを毎回描く。
   * ========================================================================== */
  var pierGeo = {
    dev: null, mainBgl: null, bgl: null, layout: null, pipe: null, tex: new Array(), views: null, bind: null, dummy: null, bindDummy: null, size: '', key: '',
    setup: function(dev, mainBgl) {
      this.release(); this.dev = dev; this.mainBgl = mainBgl;
      var F = GPUShaderStage.FRAGMENT; var uf = { sampleType: 'unfilterable-float' };
      this.bgl = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: F, texture: uf }, { binding: 1, visibility: F, texture: uf }, { binding: 2, visibility: F, texture: uf }) });
      this.layout = dev.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl, this.bgl) });
      this.dummy = dev.createTexture({ label: 'pierDummy', size: { width: 1, height: 1 }, format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING });
      var v = this.dummy.createView(); this.bindDummy = this.make(new Array(v, v, v));
      return this.layout;
    },
    make: function(v) { return this.dev.createBindGroup({ layout: this.bgl, entries: new Array({ binding: 0, resource: v.at(0) }, { binding: 1, resource: v.at(1) }, { binding: 2, resource: v.at(2) }) }); },
    drop: function() { this.tex.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.tex = new Array(); this.views = null; this.bind = null; this.size = ''; this.key = ''; },
    release: function() {
      this.drop(); if (this.dummy) { try { this.dummy.destroy(); } catch (e) {} }
      this.dev = null; this.mainBgl = null; this.bgl = null; this.layout = null; this.pipe = null; this.dummy = null; this.bindDummy = null; pierFish.release();
    },
    // 背景シェーダーと同じソースの fs_pier を使う。できあがるまでは背景側が直接計算する
    makePipe: function(mod) {
      var dev = this.dev; var self = this; if (this.pipe) return;
      dev.createRenderPipelineAsync({
        layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(this.mainBgl) }), vertex: { module: mod, entryPoint: 'vs_main' },
        fragment: { module: mod, entryPoint: 'fs_pier', targets: new Array({ format: 'r32float' }, { format: 'rgba16float' }, { format: 'rgba8unorm' }) }, primitive: { topology: 'triangle-list' }
      }).then(function(p) { if (self.dev === dev) self.pipe = p; }).catch(function(err) { if (self.dev === dev) iosDiag('SPOT 0 保存画像 pipeline失敗 (毎回計算で続行)', err); });
    },
    pass: function(enc, w, h, env) {
      if (!this.pipe) return this.bindDummy;
      var size = Math.max(2, w) + 'x' + Math.max(1, h);
      if (this.size !== size) {
        this.drop(); this.size = size; var self = this;
        this.tex = new Array('r32float', 'rgba16float', 'rgba8unorm').map(function(f) { return self.dev.createTexture({ label: 'pier_' + f, size: { width: Math.max(2, w), height: Math.max(1, h) }, format: f, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); });
        this.views = this.tex.map(function(t) { return t.createView(); }); this.bind = this.make(this.views);
      }
      var key = new Array(env.camX, env.camY, env.camZ, env.camPanYaw, env.basePitch, env.fovScale, gpu.rtW, gpu.rtH, env.timeMode, env.season).join('_');
      if (this.key !== key) {
        this.key = key;
        var p = enc.beginRenderPass(dbg.timed({ colorAttachments: this.views.map(function(vw) { return { view: vw, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }; }) }, 0));
        p.setPipeline(this.pipe); p.setBindGroup(0, gpu.mainBindGroup); p.draw(6); p.end();
      }
      return this.bind;
    }
  };

  /* ==========================================================================
   * 9-E. SPOT 0 / 4 / 6 魚群 (原本 Three.js の群れの動きを、同じGPU接続の軽い描画で再現)
   *      防波堤の裏に回った魚は保存画像の距離と比べて隠す。
   * ========================================================================== */
  var PIER_FISH_WGSL_SRC =
    UNIFORM_STRUCT_WGSL +
    'struct FishU { hemi: vec4<f32>, ground: vec4<f32>, sun: vec4<f32>, misc: vec4<f32> };' + // misc: 不透明度 / 露出 / 時刻 / マップ番号。各wは光の向き
    '@group(0) @binding(0) var<uniform> u: Uniforms;@group(0) @binding(1) var<uniform> k: FishU;@group(0) @binding(2) var u_pierT: texture_2d<f32>;' +
    CAPE_TONE_WGSL +
    'struct FOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) nrm: vec3<f32>, @location(2) tint: vec3<f32>, @location(3) dist: f32 };' +
    'fn turn(v: vec3<f32>, a: vec3<f32>) -> vec3<f32> {' + // Three.js の回転順 YXZ
      'let cz = cos(a.z); let sz = sin(a.z); let p = vec3<f32>(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);' +
      'let cx = cos(a.y); let sx = sin(a.y); let q = vec3<f32>(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);' +
      'let cy = cos(a.x); let sy = sin(a.x); return vec3<f32>(q.x * cy + q.z * sy, q.y, -q.x * sy + q.z * cy);' +
    '}' +
    '@vertex fn vs_fish(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) n: vec3<f32>, @location(3) iPos: vec4<f32>, @location(4) iRot: vec4<f32>, @location(5) iCol: vec4<f32>) -> FOut {' +
      'let bodyU = max(0.0, 0.5 - p.z); let env = pow(max(1e-5, bodyU), 1.55) * 0.095;' +
      'let lp = vec3<f32>(p.x + sin(k.misc.z * 10.5 + iPos.w - bodyU * 5.2) * env, p.y, p.z) * vec3<f32>(iCol.w, iCol.w, iRot.w);' +
      'let wl = turn(lp, iRot.xyz); let wp = vec3<f32>(iPos.x + wl.x, iPos.y + wl.y, iPos.z - wl.z);' + // Three.jsはzの向きが逆
      'let r = wp - u.u_camPosFov.xyz; let cy = cos(u.u_camAim.x); let sy = sin(u.u_camAim.x);' +
      'let vx = r.x * cy - r.z * sy; let vz = r.x * sy + r.z * cy; let fov = u.u_camPosFov.w; let asp = u.u_res.x / max(u.u_res.y, 1.0);' +
      'var o: FOut; o.pos = vec4<f32>(vx / (fov * asp), (r.y - u.u_camAim.y * vz) / fov, (vz - 0.1) * 0.99, vz);' +
      'o.uv = uv; o.nrm = turn(n / vec3<f32>(iCol.w, iCol.w, iRot.w), iRot.xyz); o.tint = iCol.rgb; o.dist = length(r); return o;' +
    '}' +
    '@fragment fn fs_fish(i: FOut) -> @location(0) vec4<f32> {' +
      'let t0 = textureLoad(u_pierT, vec2<i32>(i.pos.xy), 0).r; let t = select(t0, 1.0 / max(t0, 1e-5), k.misc.w > 5.5 && t0 > 0.0); if (t > 0.0 && t < i.dist) { discard; }' +
      // 原本の createFishTexture と同じ形 (128x64, ぼかし4px)
      'let q = vec2<f32>(i.uv.x * 128.0, (1.0 - i.uv.y) * 64.0); let e = length((q - vec2<f32>(56.0, 32.0)) / vec2<f32>(48.0, 14.0));' +
      'let body = 1.0 - smoothstep(-7.0, 7.0, (e - 1.0) * mix(14.0, 40.0, smoothstep(20.0, 48.0, abs(q.x - 56.0))));' +
      'let tail = (1.0 - smoothstep(-5.0, 5.0, abs(q.y - 32.0) - (q.x - 96.0) * 0.54)) * smoothstep(92.0, 102.0, q.x) * (1.0 - smoothstep(114.0, 124.0, q.x));' +
      'let g = clamp((q.x * 128.0 + (q.y - 8.0) * 48.0) / 18688.0, 0.0, 1.0);' +
      'let ga = mix(mix(0.85, 0.72, clamp(g / 0.45, 0.0, 1.0)), mix(0.35, 0.0, clamp((g - 0.85) / 0.15, 0.0, 1.0)), smoothstep(0.45, 0.85, g));' +
      'let isCape = k.misc.w > 3.5; let gb = select(ga, mix(mix(0.85, 0.72, clamp(g / 0.45, 0.0, 1.0)), 0.0, clamp((g - 0.45) / 0.55, 0.0, 1.0)), isCape);' +
      'let map = mix(vec3<f32>(0.0024, 0.0159, 0.0296), vec3<f32>(0.0160, 0.1070, 0.1559), smoothstep(0.0, 0.85, g));' +
      'let n = normalize(i.nrm); let ndl = max(0.0, dot(n, vec3<f32>(k.hemi.w, k.ground.w, k.sun.w)));' +
      'let lit = (mix(k.ground.rgb, k.hemi.rgb, 0.5 + 0.5 * n.y) + k.sun.rgb * ndl) * 0.31830989;' +
      'let lin = map * i.tint * lit + vec3<f32>(0.0010, 0.0117, 0.0217);' +
      // 画面に出したい明るさから、色調補正を通す前の明るさを逆算
      'let l = log(clamp(pow(max(lin, vec3<f32>(0.0)), vec3<f32>(0.45454545)), vec3<f32>(0.02), vec3<f32>(0.85)));' +
      'let hdr = select(exp(vec3<f32>(1.3722) + l * (vec3<f32>(2.6072) + l * (vec3<f32>(0.7345) + l * 0.08885))) / k.misc.y, capeTone(lin), isCape && k.misc.w < 5.5);' +
      'let a = clamp(max(body, tail) * gb * k.misc.x, 0.0, 1.0); if (a < 0.003) { discard; } return vec4<f32>(hdr, a);' +
    '}';

  var pierFish = {
    spot: -1, dev: null, pipe: null, started: false, failed: false, vbuf: null, ibuf: null, inst: null, ub: null, count: 0, bind: null, bindTex: null, bgl: null, list: null, schools: null, last: -1, data: null, n: 0,
    release: function() {
      var self = this; new Array('vbuf', 'ibuf', 'inst', 'ub').forEach(function(nm) { if (self[nm]) { try { self[nm].destroy(); } catch (e) {} } self[nm] = null; });
      this.dev = null; this.pipe = null; this.started = false; this.failed = false; this.bind = null; this.bindTex = null; this.bgl = null;
    },
    // SPOT 4 (原本): キンメダイ・アコウダイ・ミツクリザメ・リュウグウノツカイ
    POOL4: new Array(
      { cMin: 12, cMax: 22, len: 0.42, thick: 1.28, dMin: 1.05, dMax: 2.05, speed: 1.15, tint: 0xc83e3b, flash: 0.30 }, { cMin: 6, cMax: 12, len: 0.56, thick: 1.32, dMin: 1.35, dMax: 2.35, speed: 0.85, tint: 0xb84a27, flash: 0.18 },
      { cMin: 2, cMax: 4, len: 1.18, thick: 0.88, dMin: 1.55, dMax: 2.65, speed: 0.92, tint: 0x3a4256, flash: 0.14 }, { cMin: 1, cMax: 2, len: 1.95, thick: 0.42, dMin: 1.25, dMax: 2.15, speed: 0.68, tint: 0xa5c8e8, flash: 0.48 }),
    // SPOT 6 (原本): 天然タイ焼き・黄金マダイ・カツオとマグロ・白銀の幻影クジラ
    POOL6: new Array(
      { cMin: 14, cMax: 24, len: 0.32, thick: 1.38, dMin: 0.25, dMax: 0.85, speed: 0.78, tint: 0xd99b38, flash: 0.32 }, { cMin: 8, cMax: 15, len: 0.52, thick: 1.28, dMin: 0.45, dMax: 1.20, speed: 0.96, tint: 0xf0b429, flash: 0.42 },
      { cMin: 3, cMax: 7, len: 0.88, thick: 1.18, dMin: 0.75, dMax: 1.55, speed: 1.65, tint: 0x2a547e, flash: 0.38 }, { cMin: 1, cMax: 1, len: 2.35, thick: 1.18, dMin: 1.35, dMax: 2.05, speed: 0.42, tint: 0xcbd5e1, flash: 0.16 }),
    // 原本 buildFishBaseGeometry と同じ形
    mesh: function(rings, segs) {
      var P = new Array(); var I = new Array(); var i = 0; var j = 0; var c = 0;
      for (i = 0; i <= rings; i++) {
        var t = i / rings; var rx = 0.0; var ry = 0.0;
        if (t < 0.80) { var e = Math.sin(Math.pow(t / 0.80, 0.68) * Math.PI); rx = 0.072 * e; ry = 0.135 * e; } else { var tu = (t - 0.80) / 0.20; rx = 0.012 * (1.0 - tu * 0.7); ry = 0.032 + tu * 0.135; }
        for (j = 0; j <= segs; j++) {
          var a = j / segs * Math.PI * 2.0; var yo = Math.cos(a) * ry;
          if (t > 0.84 && Math.abs(Math.cos(a)) < 0.45) yo *= 1.0 - ((t - 0.84) / 0.16) * 0.68;
          P.push(new Array(Math.sin(a) * rx, yo, 0.5 - t, t, 0.5 - Math.cos(a) * 0.48, 0, 0, 0));
          if (i < rings && j < segs) { var v = i * (segs + 1) + j; I.push(v, v + segs + 1, v + 1, v + 1, v + segs + 1, v + segs + 2); }
        }
      }
      var b = P.length; P.push(new Array(0, 0.11, 0.12, 0.38, 0.1, 0, 0, 0), new Array(0, 0.21, -0.02, 0.52, 0.02, 0, 0, 0), new Array(0, 0.09, -0.14, 0.64, 0.12, 0, 0, 0)); I.push(b, b + 1, b + 2);
      for (i = 0; i < I.length; i += 3) {
        var A = P.at(I.at(i)); var B = P.at(I.at(i + 1)); var C = P.at(I.at(i + 2));
        var ux = B.at(0) - A.at(0); var uy = B.at(1) - A.at(1); var uz = B.at(2) - A.at(2); var wx = C.at(0) - A.at(0); var wy = C.at(1) - A.at(1); var wz = C.at(2) - A.at(2);
        var nx = uy * wz - uz * wy; var ny = uz * wx - ux * wz; var nz = ux * wy - uy * wx;
        for (c = 0; c < 3; c++) { var q = P.at(I.at(i + c)); q[5] += nx; q[6] += ny; q[7] += nz; }
      }
      P.forEach(function(q) { var l = Math.hypot(q.at(5), q.at(6), q.at(7)); if (l < 1e-9) { q[5] = 0; q[6] = 1; q[7] = 0; } else { q[5] /= l; q[6] /= l; q[7] /= l; } });
      return { v: new Float32Array(P.flat()), i: new Uint16Array(I.length % 2 ? I.concat(new Array(0, 0, 0)) : I), n: I.length };
    },
    lin: function(hex) { return new Array((hex >> 16) & 255, (hex >> 8) & 255, hex & 255).map(function(v) { v = v / 255.0; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); },
    spawn: function() {
      var self = this; var pool = new Array(
        { cMin: 40, cMax: 68, len: 0.20, thick: 0.82, dMin: 0.35, dMax: 0.95, speed: 1.45, tint: 0x4b93b0, flash: 0.35 },
        { cMin: 22, cMax: 38, len: 0.31, thick: 0.96, dMin: 0.55, dMax: 1.25, speed: 1.22, tint: 0x3f849e, flash: 0.26 },
        { cMin: 16, cMax: 28, len: 0.26, thick: 1.08, dMin: 0.85, dMax: 1.65, speed: 0.88, tint: 0x357288, flash: 0.20 },
        { cMin: 6, cMax: 12, len: 0.40, thick: 1.32, dMin: 1.25, dMax: 2.15, speed: 0.54, tint: 0x2b5c6e, flash: 0.12 });
      var c6 = this.spot === 6; var c4 = this.spot === 4 || c6; if (c4) pool = c6 ? this.POOL6 : this.POOL4;
      var num = c4 ? 4 : 2 + Math.floor(Math.random() * 3); var s = 0; var i = 0; this.list = new Array(); this.schools = new Array();
      for (s = 0; s < num; s++) {
        var sp = pool.at(c4 ? s : Math.floor(Math.random() * pool.length)); var cnt = sp.cMin + Math.floor(Math.random() * (sp.cMax - sp.cMin + 1));
        if (gpu.isAndroid) cnt = Math.ceil(cnt * 0.75);
        var sc = { sp: sp, tint: self.lin(sp.tint), x: c4 ? (c6 ? -3.0 + Math.random() * 16.0 : -6.0 + Math.random() * 14.0) : (Math.random() - 0.5) * 14.0, z: c4 ? (c6 ? 14.0 + Math.random() * 20.0 : 20.5 + Math.random() * 14.0) : 8.8 + Math.random() * 11.0, depth: sp.dMin + Math.random() * (sp.dMax - sp.dMin), vx: (Math.random() < 0.5 ? 1 : -1) * sp.speed * (0.75 + Math.random() * 0.4), vz: (Math.random() - 0.5) * 0.30, turn: 3.0 + Math.random() * 6.0, wait: 1.5 + Math.random() * 4.5, flash: 0.0 };
        this.schools.push(sc);
        for (i = 0; i < cnt; i++) {
          var a = Math.random() * Math.PI * 2.0; var r = Math.pow(Math.random(), 0.65) * (1.1 + Math.sqrt(cnt) * 0.17);
          this.list.push({ sc: sc, ox: Math.cos(a) * r * 1.45, oy: (Math.random() - 0.5) * 0.34, oz: Math.sin(a) * r * 0.85, vx: sc.vx, vz: sc.vz, ph: ((i + s) % 4) / 4 * Math.PI * 2.0, size: 0.82 + Math.random() * 0.36, roll: Math.random() * Math.PI * 2.0, kick: Math.random() * Math.PI * 2.0, x: sc.x + Math.cos(a) * r, y: -0.18 - sc.depth, z: sc.z + Math.sin(a) * r });
        }
      }
      this.data = new Float32Array(this.list.length * 12);
    },
    seaH: function(x, z, t, amp) { if (this.spot === 6) return Math.sin(z * 0.85 + x * 0.45 + t * 1.15) * 0.016 * Math.min(1.5, amp); if (this.spot === 4) return (Math.sin(z * 0.125 + x * 0.055 + t * 0.68) * 0.50 + Math.sin(z * 0.215 - x * 0.09 + t * 0.85) * 0.32) * amp * 0.74 - 0.15; return (Math.sin(z * 0.135 + x * 0.052 + t * 0.68) * 0.48 + Math.sin(z * 0.225 - x * 0.092 + t * 0.86) * 0.30) * amp * 0.72 - 0.18; },
    start: function() {
      this.started = true; var dev = this.dev = gpu.device; var self = this;
      try {
        var m = gpu.isAndroid ? this.mesh(10, 6) : this.mesh(14, 10); this.count = m.n; var V = GPUBufferUsage;
        this.vbuf = dev.createBuffer({ label: 'fishV', size: m.v.byteLength, usage: V.VERTEX | V.COPY_DST }); dev.queue.writeBuffer(this.vbuf, 0, m.v);
        this.ibuf = dev.createBuffer({ label: 'fishI', size: m.i.byteLength, usage: V.INDEX | V.COPY_DST }); dev.queue.writeBuffer(this.ibuf, 0, m.i);
        this.inst = dev.createBuffer({ label: 'fishInst', size: 48 * 320, usage: V.VERTEX | V.COPY_DST });
        this.ub = dev.createBuffer({ label: 'fishU', size: 64, usage: V.UNIFORM | V.COPY_DST });
        var G = GPUShaderStage; this.bgl = dev.createBindGroupLayout({ entries: new Array({ binding: 0, visibility: G.VERTEX | G.FRAGMENT, buffer: { type: 'uniform' } }, { binding: 1, visibility: G.VERTEX | G.FRAGMENT, buffer: { type: 'uniform' } }, { binding: 2, visibility: G.FRAGMENT, texture: { sampleType: 'unfilterable-float' } }) });
        var mod = dev.createShaderModule({ label: 'pierFish', code: PIER_FISH_WGSL_SRC }); var f4 = 'float32x4';
        dev.createRenderPipelineAsync({
          layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(this.bgl) }),
          vertex: { module: mod, entryPoint: 'vs_fish', buffers: new Array(
            { arrayStride: 32, attributes: new Array({ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x2' }, { shaderLocation: 2, offset: 20, format: 'float32x3' }) },
            { arrayStride: 48, stepMode: 'instance', attributes: new Array({ shaderLocation: 3, offset: 0, format: f4 }, { shaderLocation: 4, offset: 16, format: f4 }, { shaderLocation: 5, offset: 32, format: f4 }) }) },
          fragment: { module: mod, entryPoint: 'fs_fish', targets: new Array({ format: 'rgba16float', writeMask: 7, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }) }, // 透明度には距離が入っているので書かない
          primitive: { topology: 'triangle-list', cullMode: 'none' }
        }).then(function(p) { if (self.dev === dev) self.pipe = p; }).catch(function(err) { if (self.dev === dev) { self.failed = true; iosDiag('魚群 pipeline失敗 (魚なしで続行)', err); } });
      } catch (e) { this.failed = true; iosDiag('魚群の準備失敗 (魚なしで続行)', e); }
    },
    // 原本 updateFishSchools と同じ動き
    update: function(env) {
      var t = env.timeSec; var dt = this.last < 0 ? 0.016 : clampNum(t - this.last, 0.0, 0.05); this.last = t; var amp = env.waveAmp; var wind = Math.abs(env.windX); var tm = env.timeMode; var self = this; var c6 = this.spot === 6; var c4 = this.spot === 4 || c6;
      this.schools.forEach(function(sc, s) {
        var sp = sc.sp; sc.turn -= dt;
        if (sc.turn <= 0) {
          sc.turn = 5.5 + Math.random() * 7.5; var ang = Math.atan2((c4 ? 21.0 + Math.random() * 16.0 : 7.2 + Math.random() * 14.5) - sc.z, (sc.x > 0 ? -1 : 1) * ((c4 ? 8.0 : 11.0) + Math.random() * 8.0) - sc.x);
          var burst = Math.random() < 0.35 ? 1.85 : (0.85 + Math.random() * 0.45); sc.vx = Math.cos(ang) * sp.speed * burst; sc.vz = Math.sin(ang) * sp.speed * burst; sc.depth = sp.dMin + Math.random() * (sp.dMax - sp.dMin);
          if ((!c4 && burst > 1.4) || Math.random() < sp.flash * 1.8) sc.flash = 1.0;
        }
        sc.wait -= dt; if (!c4 && sc.wait <= 0) { sc.wait = 2.2 + Math.random() * 4.5; if (Math.random() < sp.flash * 2.2) sc.flash = 1.0; }
        sc.flash = Math.max(0.0, sc.flash - dt * 1.65);
        var cv = Math.sin(t * 0.55 + s * 2.1) * 0.45 * dt; var nx = sc.vx * Math.cos(cv) - sc.vz * Math.sin(cv); sc.vz = sc.vx * Math.sin(cv) + sc.vz * Math.cos(cv); sc.vx = nx;
        sc.x += sc.vx * dt; sc.z += sc.vz * dt;
        if (sc.x < (c4 ? -16.0 : -18.0)) sc.vx = Math.abs(sc.vx); if (sc.x > (c4 ? 14.0 : 18.0)) sc.vx = -Math.abs(sc.vx); if (sc.z < (c4 ? 19.5 : 6.8)) sc.vz = Math.abs(sc.vz); if (sc.z > (c4 ? 38.0 : 24.0)) sc.vz = -Math.abs(sc.vz);
      });
      var vis = c4 ? (tm > 2.5 ? 0.22 : 1.0) : tm > 2.5 ? 0.22 : (tm > 1.5 ? 0.65 : (tm > 0.5 ? 0.78 : 1.0)); var hl = env.hlPower > 0.01 && tm > 0.5 ? (tm > 2.5 ? 1.0 : 0.55) : 0.0;
      var ax = Math.sin(env.camPanYaw); var ay = env.basePitch - 0.03; var az = Math.cos(env.camPanYaw); var al = Math.hypot(ax, ay, az);
      var deep = this.lin(0x04283c); var pale = this.lin(0xbae6fd); var warm = this.lin(0xfef3c7); var d = this.data; var drag = Math.pow(0.22, dt); var rip = 0.038 + wind / 20.0 * 0.045 + Math.min(0.6, amp) * 0.035;
      this.list.forEach(function(f, i) {
        var sc = f.sc; var sp = sc.sp; var spd0 = Math.hypot(sc.vx, sc.vz) || 0.1; var fx = sc.vx / spd0; var fz = sc.vz / spd0;
        var al1 = f.ox * 2.1 - sc.flash * 0.45 + Math.pow(Math.max(0, Math.sin(t * 1.9 + f.kick)), 6.0) * 0.65; var cr = f.oz * 0.65 + sc.flash * Math.sin(f.roll) * 1.1;
        f.vx = (f.vx + ((sc.x + fx * al1 - fz * cr - f.x) * 1.35 + (sc.vx - f.vx) * 1.85) * dt) * drag; f.vz = (f.vz + ((sc.z + fz * al1 + fx * cr - f.z) * 1.35 + (sc.vz - f.vz) * 1.85) * dt) * drag;
        f.x += f.vx * dt; f.z += f.vz * dt; if (!c4 && f.z < 6.6) { f.z = 6.6; f.vz = Math.abs(f.vz) * 0.6; }
        var sea = self.seaH(f.x, f.z, t, amp); f.y += (sea - sc.depth + f.oy + Math.sin(t * 0.48 + f.roll * 0.3) * 0.28 - f.y) * Math.min(1.0, dt * 2.8);
        var sub = Math.max(0.18, sea - f.y); var fw = Math.max(0.0, Math.sin(t * 5.2 + f.roll) * 0.32 + sc.flash); var w = rip * Math.min(1.6, sub); var o = i * 12;
        d[o] = f.x + (Math.sin(f.x * 5.2 + f.z * 3.6 + t * 4.2) + 0.5 * Math.cos(f.x * 11.0 - t * 6.5)) * w; d[o + 1] = f.y; d[o + 2] = f.z + (Math.cos(f.z * 5.4 - f.x * 3.1 + t * 3.7) + 0.5 * Math.sin(f.z * 10.5 + t * 5.8)) * w; d[o + 3] = f.ph;
        d[o + 4] = Math.atan2(f.vx, -f.vz); d[o + 5] = 0.0; d[o + 6] = Math.sin(t * 2.1 + f.roll) * 0.14 + fw * 0.76; d[o + 7] = sp.len * f.size;
        var att = Math.exp(-sub * 0.85); var m1 = vis * Math.max(0.0, 1.0 - (c6 ? 0.0 : 1.0) * Math.max(0, (c4 ? 23.0 : 11.5) - f.z) * (c4 ? 0.14 : 0.16) * Math.min(1.5, amp)); var k1 = 1.0 - att * 0.68; var k2 = fw > 0.25 && tm <= 2.5 ? Math.min(0.65, (fw - 0.25) * 0.75 * att) : 0.0; var k3 = 0.0; var c = 0;
        if (hl > 0.01) { var dx = f.x - env.camX; var dy = f.y - env.camY - 0.12; var dz = f.z - env.camZ - 0.05; var dh = Math.hypot(dx, dy, dz) || 1; var ch = (dx * ax + dy * ay + dz * az) / (dh * al); if (ch > 0.965) k3 = Math.min(0.75, Math.pow((ch - 0.965) / 0.035, 1.6) * hl / (1.0 + 0.036 * dh * dh) * (0.4 + fw * 0.6)); }
        for (c = 0; c < 3; c++) d[o + 8 + c] = mixNum(mixNum(mixNum(sc.tint.at(c) * m1, deep.at(c), k1), pale.at(c), k2), warm.at(c), k3);
        d[o + 11] = sp.len * f.size * sp.thick;
      });
      var L = tm > 2.5 ? new Array(0x7aa2d4, 0.65, 0x1e3a5f, 0x071526, 0.85, 1.12) : (tm > 1.5 ? new Array(0xff9e5e, 3.0, 0x6488b4, 0x0b364a, 1.8, 1.46) : (tm > 0.5 ? new Array(0xffca85, 2.8, 0x78a8d8, 0x0c4259, 2.0, 1.46) : new Array(0xfff4e0, 3.8, 0x8ecae6, 0x0a364d, 2.5, 1.36)));
      var D = new Array(16.0, 28.0, 22.0);
      if (c6) L = new Array(0xfff4e0, 3.6, 0x8ecae6, 0x0a364d, 2.4, tm > 2.5 ? 1.12 : (tm > 0.5 ? 1.46 : 1.36));
      else if (c4) { var Q = iosReal.LIGHT[4].at(tm > 2.5 ? 3 : (tm > 1.5 ? 2 : (tm > 0.5 ? 1 : 0))); var K = env.thunder > 0.45 ? new Array(0.16, 0.44) : (env.rain > 0.35 ? new Array(0.34, 0.64) : (env.pureFog > 0.45 ? new Array(0.28, 0.74) : (env.snow > 0.45 ? new Array(0.46, 0.88) : new Array(1.0, 1.0)))); L = new Array(Q.at(1), Q.at(2) * K.at(0), Q.at(3), Q.at(4), Q.at(5) * K.at(1), 1.0); D = new Array(Q.at(0).at(0) + 18.0, Q.at(0).at(1) - 8.0, Q.at(0).at(2) + 56.0); }
      var dl = Math.hypot(D.at(0), D.at(1), D.at(2));
      var U = new Float32Array(16); var put = function(o, h, g) { self.lin(h).forEach(function(v, c) { U[o + c] = v * g; }); }; put(0, L.at(2), L.at(4)); put(4, L.at(3), L.at(4)); put(8, L.at(0), L.at(1));
      U[12] = Math.min(0.38, (env.polarized > 0.5 ? (c4 ? 0.36 : 0.34) : (c4 ? 0.09 : 0.08)) * Math.max(0.32, 1.0 - wind / 20.0 * 0.58)); U[13] = L.at(5); U[14] = t % 1000.0; U[15] = this.spot; U[3] = D.at(0) / dl; U[7] = D.at(1) / dl; U[11] = D.at(2) / dl;
      this.dev.queue.writeBuffer(this.inst, 0, d); this.dev.queue.writeBuffer(this.ub, 0, U);
    },
    draw: function(pass, env, geo) {
      if (this.failed || !geo.bind) return; // 隠れる判定に使う保存画像ができるまで描かない
      if (!this.started) this.start();
      if (!this.pipe) return;
      if (this.spot !== env.spotIdx || !this.list) { this.spot = env.spotIdx; this.last = -1; this.spawn(); }
      this.update(env);
      if (this.bindTex !== geo.bind) { this.bindTex = geo.bind; this.bind = this.dev.createBindGroup({ layout: this.bgl, entries: new Array({ binding: 0, resource: { buffer: gpu.uniformBuf } }, { binding: 1, resource: { buffer: this.ub } }, { binding: 2, resource: geo.views.at(0) }) }); }
      pass.setPipeline(this.pipe); pass.setBindGroup(0, this.bind); pass.setVertexBuffer(0, this.vbuf); pass.setVertexBuffer(1, this.inst); pass.setIndexBuffer(this.ibuf, 'uint16'); pass.drawIndexed(this.count, this.list.length);
    }
  };

  /* ==========================================================================
   * 9-G. SPOT 4 地形の保存画像 (全機種共通)
   *      原本と同じ2048pxの模様から、磯と岬の高さを1度だけ画像にする。
   *      視点が止まっている間は、磯・岬までの距離・向き・影も保存して使い回す。
   * ========================================================================== */
  var LAND_NOISE_WGSL_SRC =
    '@vertex fn vs_n(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i32(i) / 2) * 4.0 - 1.0, f32(i32(i) % 2) * 4.0 - 1.0, 0.0, 1.0); }' +
    'fn h8(x: i32, y: i32) -> f32 {' +
      'let a = x * 374761393 + y * 668265263; let b = (a ^ bitcast<i32>(bitcast<u32>(a) >> 13u)) * 1274126177; let c = bitcast<u32>(b);' +
      'return f32(((c ^ (c >> 16u)) >> 24u) & 255u) / 255.0;' +
    '}' +
    '@fragment fn fs_n(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {' +
      'let x = i32(p.x); let y = i32(p.y);' +
      'return vec4<f32>(h8(x, y), h8((x + 731) & 2047, (y + 1297) & 2047), h8((x + 1543) & 2047, (y + 419) & 2047), 1.0);' +
    '}';

  var landGeo = {
    dev: null, mainBgl: null, bglH: null, bglG: null, layout: null, pipe: null, still: new Array(), bind0: null, bindH: null, ready: false, busy: null, tex: new Array(), views: null, bind: null, size: '', key: '',
    setup: function(dev, mainBgl) {
      this.release(); this.dev = dev; this.mainBgl = mainBgl;
      var F = GPUShaderStage.FRAGMENT; var uf = { sampleType: 'unfilterable-float' }; var e = function(n) { var a = new Array(); var i = 0; for (i = 0; i < n; i++) a.push({ binding: i, visibility: F, texture: uf }); return a; };
      this.bglH = dev.createBindGroupLayout({ entries: e(2) }); this.bglG = dev.createBindGroupLayout({ entries: e(3) });
      this.layout = dev.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl, this.bglH, this.bglG) });
      return this.layout;
    },
    drop: function() { this.tex.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.tex = new Array(); this.views = null; this.bind = null; this.size = ''; this.key = ''; },
    release: function() {
      this.drop(); this.still.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.still = new Array();
      this.dev = null; this.mainBgl = null; this.bglH = null; this.bglG = null; this.layout = null; this.pipe = null; this.bind0 = null; this.bindH = null; this.ready = false; this.busy = null;
    },
    // 背景シェーダーと同じソースから地形画像を作る。できてから SPOT 4 を表示する
    prepare: function(mod) {
      if (this.ready) return Promise.resolve(); if (this.busy) return this.busy;
      var dev = this.dev; var self = this; var tri = { topology: 'triangle-list' }; var U = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      var mk = function(entry, layouts, formats) { return dev.createRenderPipelineAsync({ layout: dev.createPipelineLayout({ bindGroupLayouts: layouts }), vertex: { module: mod, entryPoint: 'vs_main' }, fragment: { module: mod, entryPoint: entry, targets: formats.map(function(f) { return { format: f }; }) }, primitive: tri }); };
      var nm = dev.createShaderModule({ label: 'landNoise', code: LAND_NOISE_WGSL_SRC }); var one = new Array('r32float');
      this.busy = Promise.all(new Array(
        dev.createRenderPipelineAsync({ layout: dev.createPipelineLayout({ bindGroupLayouts: new Array() }), vertex: { module: nm, entryPoint: 'vs_n' }, fragment: { module: nm, entryPoint: 'fs_n', targets: new Array({ format: 'rgba8unorm' }) }, primitive: tri }),
        mk('fs_reefH', new Array(this.mainBgl), one), mk('fs_capeH', new Array(this.mainBgl), one), mk('fs_land', new Array(this.mainBgl, this.bglH), new Array('r32float', 'rgba16float', 'rgba8unorm'))
      )).then(function(P) {
        if (self.dev !== dev || !gpu.device) throw new Error('GPU changed');
        var T = function(label, w, h, f) { var t = dev.createTexture({ label: label, size: { width: w, height: h }, format: f, usage: U }); self.still.push(t); return t; };
        var nT = T('landNoise2048', 2048, 2048, 'rgba8unorm'); var rT = T('landReefH', 1950, 950, 'r32float'); var cT = T('landCapeH', 1530, 1450, 'r32float');
        self.bind0 = dev.createBindGroup({ layout: self.mainBgl, entries: new Array({ binding: 0, resource: { buffer: gpu.uniformBuf } }, { binding: 1, resource: nT.createView() }, { binding: 2, resource: gpu.noiseSamp }, { binding: 3, resource: gpu.bakeTex.createView() }, { binding: 4, resource: gpu.linSamp }, { binding: 5, resource: gpu.tetraTex.createView() }) });
        self.bindH = dev.createBindGroup({ layout: self.bglH, entries: new Array({ binding: 0, resource: rT.createView() }, { binding: 1, resource: cT.createView() }) });
        var enc = dev.createCommandEncoder(); var draw = function(tex, pipe, n, bind) { var p = enc.beginRenderPass({ colorAttachments: new Array({ view: tex.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }) }); p.setPipeline(pipe); if (bind) p.setBindGroup(0, bind); p.draw(n); p.end(); };
        draw(nT, P.at(0), 3, null); draw(rT, P.at(1), 6, self.bind0); draw(cT, P.at(2), 6, self.bind0); dev.queue.submit(new Array(enc.finish()));
        self.pipe = P.at(3); self.ready = true; self.busy = null;
      }).catch(function(err) { if (self.dev === dev) self.busy = null; throw err; });
      return this.busy;
    },
    pass: function(enc, w, h, env) {
      var size = Math.max(1, w) + 'x' + Math.max(1, h); var self = this;
      if (this.size !== size) {
        this.drop(); this.size = size;
        this.tex = new Array('r32float', 'rgba16float', 'rgba8unorm').map(function(f) { return self.dev.createTexture({ label: 'land_' + f, size: { width: Math.max(1, w), height: Math.max(1, h) }, format: f, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); });
        this.views = this.tex.map(function(t) { return t.createView(); });
        this.bind = this.dev.createBindGroup({ layout: this.bglG, entries: this.views.map(function(v, i) { return { binding: i, resource: v }; }) });
      }
      var key = new Array(env.camX, env.camY, env.camZ, env.camPanYaw, env.basePitch, env.fovScale, gpu.rtW, gpu.rtH, env.timeMode, env.season).join('_');
      if (this.key !== key) {
        this.key = key;
        var p = enc.beginRenderPass(dbg.timed({ colorAttachments: this.views.map(function(vw) { return { view: vw, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }; }) }, 0));
        p.setPipeline(this.pipe); p.setBindGroup(0, this.bind0); p.setBindGroup(1, this.bindH); p.draw(6); p.end();
      }
      return this.bind;
    }
  };

  // SPOT 4 の磯の高さ (背景シェーダー getReefIsoSurfaceYCore と同式)
  function reefHeight4(xi, zi) {
    var x = xi + 1.15; var y = zi + 16.4; if (y > 76.0 || x < -14.0) return -4.5;
    var n = iosReal.n2k; var ss = iosReal.ss; var L = Math.hypot; var fr = function(v) { return v - Math.floor(v); };
    var fb = function(a, b) { var c = 1.6 * a - 1.2 * b; var d = 1.2 * a + 1.6 * b; return 0.5 * n(a, b) + 0.25 * n(c, d) + 0.125 * n(a, b, 1) + 0.0625 * n(1.6 * c - 1.2 * d, 1.2 * c + 1.6 * d); };
    var vor = function(a, b) {
      var nx = Math.floor(a); var ny = Math.floor(b); var fx = a - nx; var fy = b - ny; var d1 = 8.0; var d2 = 8.0; var id = 0.0; var i = 0; var j = 0; var H = iosReal.hash;
      for (j = -1; j <= 1; j++) for (i = -1; i <= 1; i++) { var cx = nx + i; var cy = ny + j; var rx = i + H(cx + 1.7, cy + 5.3) * 0.72 + 0.14 - fx; var ry = j + H(cx + 7.9, cy + 2.1) * 0.72 + 0.14 - fy; var d = rx * rx + ry * ry; if (d < d1) { d2 = d1; d1 = d; id = H(cx + 4.1, cy + 8.7); } else if (d < d2) d2 = d; }
      return new Array(id, Math.sqrt(d2) - Math.sqrt(d1), Math.sqrt(d1));
    };
    var wx = x + (fb(x * 0.16 + 1.4, y * 0.16 + 3.2) - 0.5) * 1.25; var wy = y + (fb(x * 0.16 + 5.1, y * 0.16 + 2.7) - 0.5) * 1.25; var e = (fb(wx * 0.34 + 2.3, wy * 0.34 + 4.1) - 0.5) * 1.65;
    var mx = (wx - 5.2) * 0.115; var my = (wy - 14.5) * 0.095; var ma = Math.atan2(my, mx); var mj = 1.02 + 0.15 * Math.cos(ma * 3.0 - 0.4) + 0.10 * Math.sin(ma * 4.0 + 1.1) + e * 0.15; var ml = L(mx, my);
    var main = ss(mj + 0.24, mj - 0.12, ml); var chaka = ss(1.12 + e * 0.15, 0.42, L((wx + 0.9) * 0.24, (wy - 18.2) * 0.28)); var nl = L((xi + 0.25) * 0.16, (zi - 18.2) * 0.22); var foot = ss(1.22 + e * 0.12, 0.45, nl);
    var wc = (wx * 0.72 + (wy - 25.5) * 0.68) * 1.20; var ax = (wx - 10.2) * 0.21; var ay = (wy - 35.8) * 0.30; var aa = Math.atan2(ay, ax); var pj = 0.80 + 0.18 * Math.cos(aa * 3.0 + 0.7) + 0.12 * Math.sin(aa * 4.0 - 1.2) + e * 0.14; var al = L(ax, ay);
    var right = Math.max(ss(pj + 0.28, pj - 0.14, al), ss(0.95 + e * 0.14, 0.38, L((wx - 6.4) * 0.32, (wy - 33.4) * 0.42)) * 0.82);
    var shelf = Math.max(ss(mj + 0.78, mj + 0.08, ml), ss(pj + 0.80, pj + 0.10, al), ss(1.55, 0.95, nl)); var above = clampNum(Math.max(main, chaka * 0.74, foot * 0.86, right) - Math.exp(-wc * wc) * 0.94, 0.0, 1.0);
    if (above <= 0.001 && shelf <= 0.001) return -4.5;
    var v1 = vor(wx * 0.52 + wy * 0.22, wy * 0.48 - wx * 0.24); var v2 = vor(wx * 1.15 - wy * 0.52, wy * 1.08 + wx * 0.48);
    var tilt = (v1.at(0) - 0.5) * 0.24 + (v1.at(2) - 0.38) * 0.16 + (v2.at(0) - 0.5) * 0.07; var seam = ss(0.09, 0.0, v1.at(1)) * 0.20 + ss(0.06, 0.0, v2.at(1)) * 0.09;
    var f1 = fb(wx * 0.72 - wy * 0.38, wy * 0.76 + wx * 0.34); var f2 = fb((1.6 * wx - 1.2 * wy) * 1.15 + 2.4, (1.2 * wx + 1.6 * wy) * 1.15 + 5.1); var dp = (wx * 0.14 - wy * 0.12 + (v1.at(0) - 0.5) * 0.10) * 1.35; var bench = (Math.floor(dp) + ss(0.52, 1.0, fr(dp))) / 1.35;
    var crack = Math.pow(1.0 - Math.abs(n(wx * 1.25 + wy * 0.72, wy * 1.35 - wx * 0.62) * 2.0 - 1.0), 8.0) * 0.12; var flat = ss(3.4, 1.0, L((xi + 0.25) * 0.48, (zi - 18.8) * 0.56));
    var top = 2.82 + bench * 0.38 + tilt + (f1 - 0.45) * 0.24 + (f2 - 0.45) * 0.12 + right * (clampNum(1.0 - al / Math.max(0.2, pj), 0.0, 1.0) * 0.90 + (f1 - 0.4) * 0.22) - seam - crack - flat * 0.58;
    var low = 1.62 + tilt * 0.22 + (f1 - 0.45) * 0.16 - seam * 0.20; var bl = clampNum(Math.max(chaka * (1.0 - main * 0.80), foot * 0.65), 0.0, 1.0);
    return mixNum(mixNum(-4.5, -0.78 + (f1 - 0.5) * 0.18, shelf), mixNum(top, low, ss(0.28, 0.82, bl)), ss(0.02, 0.32, above));
  }

  // SPOT 0 のテトラ・防波堤の内側かどうか (原本 isPointInsideTetra と同じ考え方)
  var pierUnits = null;
  function insidePier0(px, py, pz) {
    var H = iosReal.hash; var fr = iosReal.fr; var i = 0; var r = 0; var id = 0; var j = 0;
    if (!pierUnits) {
      pierUnits = new Array();
      var R = new Array(new Array(0.5, 8.9, 12.1, 15.7, 0.34, 0.28, 0.36, 1.34, 4.58, 0.18, 0.96, 0.34, 0.65), new Array(0.0, 1.7, 4.3, 6.9, 0.36, 0.26, 0.38, 0.32, 6.02, 0.22, 1.04, 0.36, 0.70), new Array(0.25, 19.3, 23.7, 29.1, 0.38, 0.24, 0.40, -0.66, 7.48, 0.16, 1.08, 0.36, 0.68));
      for (r = 0; r < 3; r++) for (id = -11; id <= 11; id++) {
        var q = R.at(r); var a = H(id, q.at(1)); var b = H(id, q.at(2)); var c = H(id, q.at(3)); var ay = a * 6.283185 + id * 2.094; var ax = (fr((r === 1 ? id + 1 : id) * 0.5) > 0.25 ? q.at(10) : q.at(9)) + (b - 0.5) * q.at(11); var az = (c - 0.5) * q.at(12);
        var c1 = Math.cos(ay); var s1 = Math.sin(ay); var c2 = Math.cos(ax); var s2 = -Math.sin(ax); var c3 = Math.cos(az); var s3 = -Math.sin(az);
        pierUnits.push({ x: (id + q.at(0)) * 2.08 + (a - 0.5) * q.at(4), y: q.at(7) + (b - 0.5) * q.at(5), z: q.at(8) + (c - 0.5) * q.at(6), m: new Array(c1 * c3 + s1 * s2 * s3, -c1 * s3 + s1 * s2 * c3, -s1 * c2, c2 * s3, c2 * c3, s2, s1 * c3 - c1 * s2 * s3, -s1 * s3 - c1 * s2 * c3, c1 * c2) });
      }
    }
    if (pz <= 3.12 && py <= 2.02) return true;
    for (i = 0; i < pierUnits.length; i++) {
      var u = pierUnits.at(i); var dx = px - u.x; var dy = py - u.y; var dz = pz - u.z; if (dx * dx + dy * dy + dz * dz > 2.75) continue;
      var m = u.m; var lx = (m[0] * dx + m[1] * dy + m[2] * dz) / 1.34; var ly = (m[3] * dx + m[4] * dy + m[5] * dz) / 1.34; var lz = (m[6] * dx + m[7] * dy + m[8] * dz) / 1.34; var r2 = lx * lx + ly * ly + lz * lz; if (r2 > 1.65) continue; if (r2 < 0.28) return true;
      for (j = 0; j < 4; j++) { var h = j === 0 ? ly : (j === 1 ? -0.33333334 * ly - 0.94280904 * lz : (j === 2 ? 0.81649658 : -0.81649658) * lx - 0.33333334 * ly + 0.47140452 * lz); if (h > -0.05 && h < 1.22) { var rad = 0.545 - 0.1966 * clampNum(h, 0.0, 1.18); if (r2 - h * h < rad * rad) return true; } }
    }
    return false;
  }

  /* ==========================================================================
   * 9-H. SPOT 6 黄金バナナ湖の保存画像 (全機種共通)
   *      足場・小屋・桟橋・岩は、陰影まで仕上げた絵を保存して使い回す。止まっている間に
   *      位置を少しずつずらして重ね、輪郭と木目のザラつきを消す。映り込みは水面から見上げた絵を
   *      保存し、波で曲げて参照する。空は小さな画像に描き、少し間隔をあけて更新する。
   * ========================================================================== */
  var bayGeo = {
    dev: null, mainBgl: null, bglS: null, bglG: null, layout: null, pipes: null, still: new Array(), bind0: null, bindS: null, skyView: null, skyAt: 0, ready: false, busy: null, tex: new Array(), views: null, bind: null, size: '', key: '', mood: '', n: 0, soft: 0,
    JIT: new Array(0, 0, -0.25, 0.1667, 0.25, -0.1667, -0.375, -0.3889, 0.125, 0.2778, -0.125, -0.0556, 0.375, 0.3889, -0.4375, -0.2778),
    setup: function(dev, mainBgl) {
      this.release(); this.dev = dev; this.mainBgl = mainBgl;
      var F = GPUShaderStage.FRAGMENT; var e = function(types) { return types.map(function(t, i) { return { binding: i, visibility: F, texture: { sampleType: t } }; }); }; var uf = 'unfilterable-float';
      this.bglS = dev.createBindGroupLayout({ entries: e(new Array('float', 'float')) }); this.bglG = dev.createBindGroupLayout({ entries: e(new Array(uf, uf, uf, 'float', uf)) });
      this.layout = dev.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl, this.bglS, this.bglG) });
      return this.layout;
    },
    drop: function() { this.tex.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.tex = new Array(); this.views = null; this.bind = null; this.size = ''; this.key = ''; this.mood = ''; this.n = 0; this.soft = 0; },
    release: function() {
      this.drop(); this.still.forEach(function(t) { try { t.destroy(); } catch (e) {} }); this.still = new Array();
      this.dev = null; this.mainBgl = null; this.bglS = null; this.bglG = null; this.layout = null; this.pipes = null; this.bind0 = null; this.bindS = null; this.skyView = null; this.skyAt = 0; this.ready = false; this.busy = null;
    },
    // 背景シェーダーと同じソースの部品を用意する。できてから SPOT 6 を表示する
    prepare: function(mod) {
      if (this.ready) return Promise.resolve(); if (this.busy) return this.busy;
      var dev = this.dev; var self = this; var tri = { topology: 'triangle-list' }; var U = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING; var hf = 'rgba16float';
      var avg = { srcFactor: 'constant', dstFactor: 'one-minus-constant', operation: 'add' }; var top = { srcFactor: 'one', dstFactor: 'one', operation: 'max' }; var mean = { color: avg, alpha: avg }; var near = { color: top, alpha: top };
      var mk = function(entry, targets) { return dev.createRenderPipelineAsync({ layout: dev.createPipelineLayout({ bindGroupLayouts: new Array(self.mainBgl) }), vertex: { module: mod, entryPoint: 'vs_main' }, fragment: { module: mod, entryPoint: entry, targets: targets }, primitive: tri }); };
      var nm = dev.createShaderModule({ label: 'bayNoise', code: LAND_NOISE_WGSL_SRC });
      this.busy = Promise.all(new Array(
        dev.createRenderPipelineAsync({ layout: dev.createPipelineLayout({ bindGroupLayouts: new Array() }), vertex: { module: nm, entryPoint: 'vs_n' }, fragment: { module: nm, entryPoint: 'fs_n', targets: new Array({ format: 'rgba8unorm' }) }, primitive: tri }),
        mk('fs_ridge', new Array({ format: hf })), mk('fs_sky', new Array({ format: hf })),
        mk('fs_bay', new Array({ format: hf, blend: mean }, { format: 'rg16float', blend: near }, { format: 'rgba8unorm', blend: mean })),
        mk('fs_mirror', new Array({ format: hf, blend: mean }, { format: 'rg16float', blend: near }))
      )).then(function(P) {
        if (self.dev !== dev || !gpu.device) throw new Error('GPU changed');
        var T = function(label, w, h, f) { var t = dev.createTexture({ label: label, size: { width: w, height: h }, format: f, usage: U }); self.still.push(t); return t; };
        var enc = dev.createCommandEncoder(); var draw = function(view, pipe, n, bind) { var p = enc.beginRenderPass({ colorAttachments: new Array({ view: view, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }) }); p.setPipeline(pipe); if (bind) p.setBindGroup(0, bind); p.draw(n); p.end(); };
        self.bind0 = landGeo.bind0; // 原本と同じ2048pxの模様。SPOT 4 で作成済みなら共用する
        if (!self.bind0) {
          var nT = T('bayNoise2048', 2048, 2048, 'rgba8unorm'); draw(nT.createView(), P.at(0), 3, null);
          self.bind0 = dev.createBindGroup({ layout: self.mainBgl, entries: new Array({ binding: 0, resource: { buffer: gpu.uniformBuf } }, { binding: 1, resource: nT.createView() }, { binding: 2, resource: gpu.noiseSamp }, { binding: 3, resource: gpu.bakeTex.createView() }, { binding: 4, resource: gpu.linSamp }, { binding: 5, resource: gpu.tetraTex.createView() }) });
        }
        var rV = T('bayRidge', 4096, 1, hf).createView(); draw(rV, P.at(1), 6, self.bind0); dev.queue.submit(new Array(enc.finish()));
        self.skyView = (gpu.isAndroid ? T('baySky', 512, 256, hf) : T('baySky', 1024, 512, hf)).createView();
        self.bindS = dev.createBindGroup({ layout: self.bglS, entries: new Array({ binding: 0, resource: rV }, { binding: 1, resource: self.skyView }) });
        self.pipes = P; self.skyAt = 0; self.ready = true; self.busy = null;
      }).catch(function(err) { if (self.dev === dev) self.busy = null; throw err; });
      return this.busy;
    },
    // 描く前に、保存画像を作り直すか重ねるかを決めて、ずらす量をシェーダーへ渡す
    plan: function(env, w, h) {
      if (!this.ready) return; var self = this; w = Math.max(1, w); h = Math.max(1, h); var size = w + 'x' + h;
      if (this.size !== size) {
        this.drop(); this.size = size; var k = gpu.isAndroid ? 0.5 : 0.6; var mw = Math.max(1, Math.round(w * k)); var mh = Math.max(1, Math.round(h * k));
        var T = function(tw, th, f) { return self.dev.createTexture({ label: 'bay_' + f, size: { width: tw, height: th }, format: f, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); };
        this.tex = new Array(T(w, h, 'rg16float'), T(w, h, 'rgba16float'), T(w, h, 'rgba8unorm'), T(mw, mh, 'rgba16float'), T(mw, mh, 'rg16float'));
        var v = this.views = this.tex.map(function(t) { return t.createView(); }); // 0番は距離 (魚の遮蔽判定にも使う)
        this.bind = this.dev.createBindGroup({ layout: this.bglG, entries: new Array(1, 0, 2, 3, 4).map(function(j, i) { return { binding: i, resource: v.at(j) }; }) });
      }
      var f = bakeMgr.uData; var i = 0; var key = new Array(env.camX, env.camY, env.camZ, env.camPanYaw, env.basePitch, env.fovScale, gpu.rtW, gpu.rtH).join('_');
      var m = new Array(env.timeMode, env.season, env.hlPower > 0.01 ? 1 : 0, Math.round(f[8] * 200)); for (i = 12; i < 17; i++) m.push(Math.round(f[i] * 40)); var mood = m.join('_');
      if (this.key !== key) { this.key = key; this.mood = mood; this.n = 0; this.soft = 0; this.skyAt = 0; }
      else if (this.mood !== mood) { this.mood = mood; if (this.n >= 8) this.soft = 16; else this.n = 0; } // 天候の移り変わりは、前の絵から少しずつ混ぜる
      var q = (this.n % 8) * 2; f[112] = this.JIT.at(q); f[113] = this.JIT.at(q + 1);
    },
    pass: function(enc) {
      if (!this.bind) return null; var now = performance.now(); var self = this;
      if (this.skyAt === 0 || now - this.skyAt >= (gpu.isAndroid ? 120 : 48)) {
        this.skyAt = now; var s = enc.beginRenderPass({ colorAttachments: new Array({ view: this.skyView, clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }) });
        s.setPipeline(this.pipes.at(2)); s.setBindGroup(0, this.bind0); s.draw(6); s.end();
      }
      if (this.n < 8 || this.soft > 0) {
        var k = this.n < 8 ? 1.0 / (this.n + 1) : 1.0 / 6.0; var first = this.n === 0; if (this.n >= 8) this.soft--; this.n = this.n < 15 ? this.n + 1 : 8;
        var at = function(ids) { return ids.map(function(j) { return { view: self.views.at(j), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: first ? 'clear' : 'load', storeOp: 'store' }; }); };
        var run = function(desc, pipe) { var p = enc.beginRenderPass(desc); p.setPipeline(pipe); p.setBlendConstant({ r: k, g: k, b: k, a: k }); p.setBindGroup(0, self.bind0); p.draw(6); p.end(); };
        run(dbg.timed({ colorAttachments: at(new Array(1, 0, 2)) }, 0), this.pipes.at(3)); run({ colorAttachments: at(new Array(3, 4)) }, this.pipes.at(4));
      }
      return this.bind;
    }
  };

  // SPOT 6 の足場・小屋・桟橋・小舟・岩の内側かどうか (背景シェーダーと同じ配置)
  function insideBay6(x, y, z) {
    if (Math.abs(x) < 2.87 && z < 2.0 && y < 2.23) return true;
    if (x > -11.9 && x < -3.3 && z < 4.72 && y < 1.54) return true;
    var px = (x + 9.5) / 1.88; var py = y / 1.88; var pz = (z - 6.2) / 1.88; var ca = Math.cos(-0.15); var sa = Math.sin(-0.15); var lx = px * ca - pz * sa; var lz = px * sa + pz * ca;
    if (Math.abs(lx - 0.45) < 0.97 && lz > 1.4 && lz < 18.2 && py < 0.84) return true;
    if (lx > -1.8 && lx < 2.0 && lz > -1.7 && lz < 2.0 && py < 0.84) return true;
    if (Math.abs(lx) < 1.74 && Math.abs(lz) < 1.64 && py < 3.48 - Math.abs(lx) * 0.68) return true;
    if (Math.abs(lx - 2.28) < 0.60 && Math.abs(lz - 5.2) < 1.60 && py < 0.30) return true;
    if (x > 27.0 && z > 50.0 && y < 16.1) {
      var h = clampNum((y + 0.25) / 16.368, 0.0, 1.0); var ss = iosReal.ss; var bend = -((1.0 - Math.cos(h * 1.72)) * 0.68 + Math.pow(h, 2.05) * 0.42) * 11.785 + Math.sin(h * 3.14159) * 1.309;
      var r = (0.14 + (1.35 + 1.85 * Math.sin(Math.pow(h, 0.78) * 3.14159)) * ss(1.0, 0.84, h) + ss(0.24, 0.0, h) * 1.45) * 1.67 + 0.25; var ax = (x - 46.5 - bend) / r; var az = (z - 65.0) / (r * 0.82);
      return ax * ax + az * az < 1.0;
    }
    return false;
  }

  // fishing.txt から呼ぶ着水判定。画面上の位置 (左下が0,0・右上が1,1) が、いま見えている地形なら true、水面なら false。
  // 判定できないマップや描画前は null を返すので、呼び出し側は従来の判定を使う
  window.checkNogaminWebGPUScreenHit = function(spotIdx, uvX, uvY) {
    var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10); var c = gpu.lastView;
    if ((sk !== 0 && sk !== 4 && sk !== 6) || !c || c.spot !== sk || !gpu.ready) return null;
    var asp = gpu.rtW / Math.max(1, gpu.rtH); var sx = (Number(uvX) * 2.0 - 1.0) * asp; var sy = Number(uvY) * 2.0 - 1.0; if (!isFinite(sx) || !isFinite(sy)) return null;
    var k = (1.0 - (sk === 6 ? 0.036 : 0.042) * (sx * sx + sy * sy)) * c.fov; var rx = sx * k; var ry = sy * k + c.pitch; var cy = Math.cos(c.yaw); var syw = Math.sin(c.yaw); var dx = rx * cy + syw; var dz = cy - rx * syw;
    if (ry > -0.01) return null; // 水平線より上
    var wl = sk === 6 ? 0.0 : (sk === 4 ? -0.15 : -0.18); var end = (c.y - wl) / -ry; var t = 0.4;
    if (sk === 6) {
      for (t = 0.5; t < end && t < 90.0; t += 0.10 + t * 0.004) if (insideBay6(c.x + dx * t, c.y + ry * t, c.z + dz * t)) return true;
      return insideBay6(c.x + dx * end, 0.0, c.z + dz * end);
    }
    if (sk === 0) {
      for (t = 1.1; t < end && c.z + dz * t < 9.8; t += 0.11) if (insidePier0(c.x + dx * t, c.y + ry * t, c.z + dz * t)) return true;
      return c.z + dz * end < 9.8 && insidePier0(c.x + dx * end, wl, c.z + dz * end);
    }
    var ground = function(x, z) { return Math.max(z < 27.0 ? reefHeight4(x, z) : -4.5, z > 19.0 && x < 14.0 ? iosReal.groundY4(x, z) : -4.5); };
    var i = 0;
    for (i = 0; i < 90 && t < end; i++) {
      var gap = c.y + ry * t - ground(c.x + dx * t, c.z + dz * t); if (gap <= 0.0) return true;
      t += Math.max(0.10 + t * 0.006, gap * 0.45);
    }
    return ground(c.x + dx * end, c.z + dz * end) > wl - 0.10;
  };

  // fishing.txt から呼ぶ、ウキを置ける水面の範囲 (画面の下端0〜上端1)。最短の投げが near、最長が far。
  // 地形より手前や水平線より上にウキが出ないよう、各マップの視点に合わせてある。null なら従来の値を使う
  window.getNogaminWebGPUWaterRange = function(spotIdx) {
    var sk = clampNum(Math.round(Number(spotIdx) || 0), 0, 10);
    if (sk === 0) return { near: 0.400, far: 0.700 };
    if (sk === 4) return { near: 0.290, far: 0.592 };
    if (sk === 6) return { near: 0.290, far: 0.605 };
    return null;
  };

  /* ==========================================================================
   * 9-A. 機種別の構成 (1ファイル内で PC / iOS系 / Android を分ける)
   *      pc     : Three.js + EZTree (原本の木)              目標60fps
   *      ios    : 専用レンダラー + 自作の木 (EZTree不使用)    目標30fps以上
   *      android: 専用レンダラー + 軽量化したEZTreeの木      目標30fps
   * ========================================================================== */
  var PROFILES = {
    pc: { name: 'PC', goal: 60, floor: 54, latMax: 14, leaf: new Array(1.0, 0.75, 0.55, 0.40), px: new Array(1.0, 1.0, 0.85, 0.72), layer: new Array(1.0, 0.85, 0.72, 0.60), plantMs: new Array(40, 48, 60, 75), bgMs: new Array(30, 30, 38, 46), bg0Ms: new Array(0, 0, 30, 38), bg6Ms: new Array(0, 0, 30, 38) },
    ios: { name: 'iOS', goal: 30, floor: 27, latMax: 28, leaf: new Array(1.0, 0.80, 0.62, 0.48), px: new Array(1.0, 0.90, 0.80, 0.70), layer: new Array(1.0, 0.90, 0.80, 0.70), plantMs: new Array(30, 30, 45, 60), bgMs: new Array(30, 30, 30, 40), bg0Ms: new Array(30, 30, 30, 40), bg6Ms: new Array(0, 0, 30, 40) },
    android: { name: 'Android', goal: 30, floor: 28, latMax: 28, leaf: new Array(1.0, 0.76, 0.56, 0.40), px: new Array(1.0, 0.90, 0.80, 0.70), layer: new Array(0.90, 0.82, 0.74, 0.66), plantMs: new Array(60, 75, 95, 120), bgMs: new Array(30, 45, 60, 62), bg0Ms: new Array(30, 30, 45, 60), bg6Ms: new Array(30, 30, 45, 60) }
  };
  function detectProfile() {
    var ua = String((typeof navigator !== 'undefined' && navigator.userAgent) || ''); var touch = Number(navigator.maxTouchPoints) || 0;
    if (/iPhone|iPad|iPod/i.test(ua) || (/Macintosh/i.test(ua) && touch > 1)) return 'ios';
    if (/Android/i.test(ua)) return 'android';
    // Androidの「PC版サイト」表示は Linux のPCと名乗るため、指操作の端末かどうかで見分ける
    if (/Linux|CrOS/i.test(ua) && touch > 1 && typeof window.matchMedia === 'function' && window.matchMedia('(pointer: coarse)').matches) return 'android';
    return 'pc';
  }

  // 実測fpsが目標を下回り続けたら、葉の枚数・解像度・更新間隔を1段ずつ軽くする (深淵急流)
  var pace = {
    level: 0, on: false, start: 0, calls: 0, frames: 0, latSum: 0, latN: 0, fps: 0, lat: 0, low: 0, high: 0, raised: false, forced: -1, mem: {}, plantAt: 0, plantN: 0, bgN: 0, moveN: 0, held: null, stat: '',
    hold: function(env) {
      var h = this.held; var f = bakeMgr.uData;
      if (h && Math.abs(env.camPanYaw - h.y) < 0.0013 && Math.abs(env.basePitch - h.p) < 0.0013 && Math.abs(env.camX - h.x) < 0.006 && Math.abs(env.camY - h.v) < 0.006 && env.camZ === h.z) {
        env.camPanYaw = h.y; env.basePitch = h.p; env.camX = h.x; env.camY = h.v;
        f[52] = h.x; f[53] = h.v; f[56] = h.y; f[57] = h.p;
        return;
      }
      this.moveN++; this.held = { y: env.camPanYaw, p: env.basePitch, x: env.camX, v: env.camY, z: env.camZ };
    },
    P: function() { return PROFILES[gpu.profile]; },
    of: function(name) { return this.P()[name].at(this.level); },
    reset: function(now, wait) { this.start = now + wait; this.calls = 0; this.frames = 0; this.latSum = 0; this.latN = 0; },
    painted: function() { this.frames++; },
    landed: function(ms) { this.latSum += ms; this.latN++; },
    step: function(spot, busy) {
      var now = performance.now(); this.calls++; dbg.show(now);
      if (this.spot !== spot) { this.mem[this.spot] = this.level; this.level = this.mem[spot] || 0; this.raised = false; }
      if (this.forced >= 0) this.level = this.forced;
      if (this.spot !== spot || busy) { this.spot = spot; this.low = 0; this.high = 0; this.reset(now, busy ? 1500 : 2500); return; }
      if (now < this.start) { this.calls = 0; this.frames = 0; this.latSum = 0; this.latN = 0; return; }
      var span = now - this.start; if (span < 1500) return;
      var p = this.P(); var fps = this.frames * 1000 / span; var calls = this.calls * 1000 / span; var lat = this.latN > 0 ? this.latSum / this.latN : 0;
      this.fps = fps; this.lat = lat; this.reset(now, 0);
      this.stat = '水 ' + (this.bgN * 1000 / span).toFixed(0) + '/秒  植物 ' + (this.plantN * 1000 / span).toFixed(0) + '/秒  視点の動き ' + (this.moveN * 1000 / span).toFixed(0) + '/秒  保存画像 ' + ((spot === 0 ? pierGeo.key : (spot === 8 ? abyssGeo.stKey : (spot === 4 ? landGeo.key : (spot === 6 ? bayGeo.key : '')))) ? '使用' : '未使用');
      dbg.per.set(spot, fps.toFixed(0) + 'fps GPU待ち' + lat.toFixed(0) + 'ms 背景' + gpu.bgW + 'x' + gpu.bgH + ' 軽さ' + this.level + '段');
      this.bgN = 0; this.plantN = 0; this.moveN = 0;
      if ((spot !== 8 && spot !== 0 && spot !== 4 && spot !== 6) || this.forced >= 0 || calls < 12 || document.hidden) return;
      // GPUが詰まっている時だけ軽くする (30Hz表示や省電力で呼び出し自体が少ない場合は対象外)
      if (fps < p.floor && (lat > p.latMax || fps < calls * 0.85)) {
        this.high = 0; this.low++;
        if (this.low >= 2 && this.level < 3) { this.level++; this.low = 0; this.reset(now, 1200); }
      } else {
        this.low = 0;
        // 余裕が15秒ほど続いたら1度だけ1段戻す
        if (this.level > 0 && !this.raised && fps >= p.goal * 0.96 && lat < p.latMax * 0.45) { this.high++; if (this.high >= 10) { this.level--; this.high = 0; this.raised = true; this.reset(now, 1200); } } else this.high = 0;
      }
    }
  };
  /* ==========================================================================
   * 9-F. デバッグ表示 (全機種共通)
   *      PC: F8 で開閉 / Shift+F8 で内容をコピー / F9 で軽さを切り替え
   *      スマホ・タブレット: 3本指タップで開閉。ボタンでも操作できる
   * ========================================================================== */
  var dbg = {
    box: null, txt: null, bar: null, at: 0, gaps: new Array(), lastPaint: 0, errs: new Array(), errN: 0, per: new Map(), glName: '', lowName: '', gpuT: new Array('', '', ''), qs: null, qRes: null, qBuf: null, qDev: null, qBusy: false, qMask: 0, qNow: false, note: '',
    err: function(where, e) { var m = where + ': ' + String(e && e.message ? e.message : e).replace(/\s+/g, ' ').slice(0, 160); this.errN++; if (this.errs.indexOf(m) < 0) { this.errs.push(m); if (this.errs.length > 4) this.errs.shift(); } },
    paint: function() { var n = performance.now(); if (this.lastPaint > 0 && n - this.lastPaint < 1000) { this.gaps.push(n - this.lastPaint); if (this.gaps.length > 240) this.gaps.shift(); } this.lastPaint = n; },
    // 使用中のGPUの種類を名前から見分ける
    kind: function() {
      var s = (gpu.adapterName + ' ' + this.glName).toLowerCase(); var v = gpu.adapterName.toLowerCase();
      if (/swiftshader|basic render|llvmpipe|software/.test(s) || /google/.test(v)) return 'ソフトウェア描画 (GPU未使用。極端に遅い)';
      if (/nvidia|geforce|rtx|gtx/.test(v)) return '外付けGPU (NVIDIA)';
      if (/intel/.test(v)) return /arc\(tm\) [ab]\d/.test(s) ? '外付けGPU (Intel Arc)' : 'CPU内蔵GPU (Intel)';
      if (/amd|radeon/.test(v)) return /radeon\(tm\) graphics|vega|\b[6789]\d0m\b/.test(s) ? 'CPU内蔵GPU (AMD)' : 'AMD GPU';
      if (/apple/.test(v)) return 'Apple GPU'; if (/qualcomm|adreno|arm|mali|img|samsung/.test(v)) return 'スマホ用GPU'; return '不明';
    },
    // WebGPUは製品名を隠すことがあるため、WebGL側の名前と省電力指定時のGPUも調べる (開いた時に1度だけ)
    probe: function() {
      if (this.glName) return; this.glName = '取得できません'; var self = this;
      try {
        var c = document.createElement('canvas'); c.width = 1; c.height = 1; var g = c.getContext('webgl', { powerPreference: 'high-performance' }); var x = g && g.getExtension && g.getExtension('WEBGL_debug_renderer_info');
        if (x) this.glName = String(g.getParameter(x.UNMASKED_RENDERER_WEBGL)); var l = g && g.getExtension && g.getExtension('WEBGL_lose_context'); if (l) l.loseContext();
      } catch (e) {}
      try { navigator.gpu.requestAdapter({ powerPreference: 'low-power' }).then(function(a) { var i = (a && a.info) || {}; self.lowName = new Array(i.vendor, i.architecture, i.device, i.description).filter(Boolean).join(' ') || '名前なし'; }).catch(function() {}); } catch (e2) {}
    },
    // GPUの実処理時間 (PCで対応している時だけ)。0:保存画像 1:背景 2:仕上げ
    frame: function() {
      this.qNow = false; if (!this.box || this.qBusy || !gpu.device || !gpu.device.features || !gpu.device.features.has('timestamp-query')) return;
      if (this.qDev !== gpu.device) {
        this.qDev = gpu.device; try {
          this.qs = gpu.device.createQuerySet({ type: 'timestamp', count: 6 }); this.qRes = gpu.device.createBuffer({ size: 48, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }); this.qBuf = gpu.device.createBuffer({ size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        } catch (e) { this.qs = null; }
      }
      this.qNow = Boolean(this.qs); this.qMask = 0;
    },
    timed: function(desc, k) { if (this.qNow) { desc.timestampWrites = { querySet: this.qs, beginningOfPassWriteIndex: k * 2, endOfPassWriteIndex: k * 2 + 1 }; this.qMask |= 1 << k; } return desc; },
    resolve: function(enc) { if (this.qNow && this.qMask) { enc.resolveQuerySet(this.qs, 0, 6, this.qRes, 0); enc.copyBufferToBuffer(this.qRes, 0, this.qBuf, 0, 48); } },
    read: function() {
      if (!this.qNow || !this.qMask) return; this.qNow = false; this.qBusy = true; var self = this; var b = this.qBuf; var mask = this.qMask;
      b.mapAsync(GPUMapMode.READ).then(function() { var t = new BigUint64Array(b.getMappedRange().slice(0)); b.unmap(); var k = 0; for (k = 0; k < 3; k++) if (mask & (1 << k)) { var d = Number(t[k * 2 + 1] - t[k * 2]) / 1e6; if (d >= 0 && d < 1000) self.gpuT[k] = d.toFixed(1) + 'ms'; } self.qBusy = false; }).catch(function() { self.qBusy = false; });
    },
    text: function(full) {
      var spot = gpu.activeSpotKey; var g = this.gaps.slice().sort(function(a, b) { return a - b; }); var worst = g.length > 20 ? g.at(Math.floor(g.length * 0.99)) : 0; var p = pace; var kind = this.kind(); var L = new Array();
      L.push('【デバッグ 第20弾】' + p.P().name + '版  SPOT ' + spot + ' ' + getPreset(Math.max(0, spot)).name);
      L.push('GPU: ' + kind); L.push('  WebGPU: ' + (gpu.adapterName.replace('GPU: ', '') || '名前なし')); L.push('  WebGL : ' + this.glName); if (full || (this.lowName && gpu.adapterName.indexOf(this.lowName) < 0)) L.push('  省電力指定: ' + (this.lowName || '-'));
      if (gpu.profile === 'pc' && /内蔵|ソフト/.test(kind)) L.push('  ※外付けGPUがあるPCなら切り替えで速くなります:', '   Windows設定→システム→ディスプレイ→グラフィック', '   →Chromeを追加→「高パフォーマンス」→Chromeを再起動');
      L.push('速さ: ' + p.fps.toFixed(0) + 'fps  最も遅い1%: ' + (worst > 0 ? (1000 / worst).toFixed(0) + 'fps' : '-') + '  GPU待ち ' + p.lat.toFixed(0) + 'ms');
      if (this.gpuT.at(1)) L.push('GPU実時間: 背景 ' + this.gpuT.at(1) + '  仕上げ ' + this.gpuT.at(2) + (spot === 0 || spot === 4 || spot === 6 ? '  保存画像 ' + (this.gpuT.at(0) || '-') : ''));
      L.push('解像度: 背景 ' + gpu.bgW + 'x' + gpu.bgH + '  植物 ' + gpu.thW + 'x' + gpu.thH + '  出力 ' + gpu.rtW + 'x' + gpu.rtH);
      L.push('軽さ: ' + p.level + '段 (' + (p.forced < 0 ? '自動' : '固定') + ')' + (gpu.ownVeg ? '  画質 ' + iosQ.get().name : '')); L.push(p.stat);
      if (gpu.safeMode) L.push('※安全モード中 (植物を省略)'); L.push('エラー: ' + this.errN + '件' + (this.errs.length ? '  ' + this.errs.at(-1) : ''));
      if (full) {
        this.per.forEach(function(v, k) { L.push('  SPOT ' + k + ': ' + v); }); this.errs.forEach(function(e) { L.push('  ' + e); });
        L.push('画面 ' + window.innerWidth + 'x' + window.innerHeight + ' x' + (window.devicePixelRatio || 1) + '  CPU ' + (navigator.hardwareConcurrency || '-') + 'スレッド  メモリ ' + (navigator.deviceMemory || '-') + 'GB'); L.push(String(navigator.userAgent));
      }
      if (this.note) L.push(this.note); return L.join('\n');
    },
    copy: function() {
      var self = this; var s = this.text(true); var done = function(ok) { self.note = ok ? '→ コピーしました。そのまま貼り付けてください' : '→ コピーできません。画面を撮影してください'; self.at = 0; setTimeout(function() { self.note = ''; }, 4000); };
      var old = function() { try { var a = document.createElement('textarea'); a.value = s; a.style.cssText = 'position:fixed;left:-999px;'; document.body.appendChild(a); a.select(); var ok = document.execCommand('copy'); a.remove(); done(ok); } catch (e) { done(false); } };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(s).then(function() { done(true); }, old); else old();
    },
    // 自動 → 0段(最高画質) → 1 → 2 → 3段(最軽量) → 自動
    cycle: function() { pace.forced = pace.forced >= 3 ? -1 : pace.forced + 1; if (pace.forced >= 0) pace.level = pace.forced; this.at = 0; if (!this.box) this.toggle(); },
    button: function(label, fn) {
      var b = document.createElement('button'); b.textContent = label; b.style.cssText = 'pointer-events:auto;margin:4px 6px 0 0;padding:6px 10px;font:12px monospace;color:#d1fae5;background:#14532d;border:1px solid #34d399;border-radius:6px;';
      new Array('pointerdown', 'mousedown', 'touchstart', 'touchend').forEach(function(n) { b.addEventListener(n, function(e) { e.stopPropagation(); }, { passive: true }); });
      b.addEventListener('click', function(e) { e.stopPropagation(); fn(); if (b.blur) b.blur(); }); this.bar.appendChild(b);
    },
    toggle: function() {
      if (this.box) { this.box.remove(); this.box = null; return; } var self = this;
      this.box = document.createElement('div'); this.txt = document.createElement('div'); this.bar = document.createElement('div');
      this.box.style.cssText = 'position:fixed;left:6px;top:6px;max-width:96vw;z-index:99998;background:rgba(4,14,28,0.86);color:#a7f3d0;border-radius:6px;padding:6px 9px;font:12px/1.45 monospace;pointer-events:none;'; this.txt.style.cssText = 'white-space:pre-wrap;word-break:break-word;';
      this.box.appendChild(this.txt); this.box.appendChild(this.bar); this.button('コピー', function() { self.copy(); }); this.button('軽さ切替', function() { self.cycle(); }); this.button('閉じる', function() { self.toggle(); });
      document.body.appendChild(this.box); this.probe(); this.at = 0;
    },
    show: function(now) { if (!this.box || now - this.at < 500) return; this.at = now; this.txt.textContent = this.text(false); }
  };
  window.addEventListener('keydown', function(e) { if (e.key === 'F8') { if (e.shiftKey) dbg.copy(); else dbg.toggle(); } else if (e.key === 'F9') dbg.cycle(); });
  window.addEventListener('touchstart', function(e) { if (e.touches && e.touches.length === 3) dbg.toggle(); }, { passive: true });

  /* ==========================================================================
   * 9. WebGPU 4段階HDRパイプライン管理状態
   * ========================================================================== */
  var gpu = {
    initStarted: false,
    ready: false,
    device: null,
    ctx: null,
    canvas: null,
    format: 'bgra8unorm',
    uniformBuf: null,
    noiseTex: null,
    noiseSamp: null,
    bakeTex: null,
    bakeSpotLoaded: -1,
    tetraTex: null,
    linSamp: null,
    fallbackThreeTex: null,
    mainBgl: null,
    mainLayout: null,
    mainBindGroup: null,
    overlayBgl: null,
    overlayPipe: null,
    postBgl: null,
    bloomXPipe: null,
    bloomYPipe: null,
    compPipe: null,
    pipelineCache: new Map(),
    pendingSpots: new Set(),
    activeSpotKey: -1,
    hdrBgTex: null,
    hdrMergedTex: null,
    bloomTexA: null,
    bloomTexB: null,
    threeTex: null,
    hdrBgView: null,
    hdrMergedView: null,
    bloomViewA: null,
    bloomViewB: null,
    threeView: null,
    bgOverlay: null,
    bgOverlayDummy: null,
    bgBloomX: null,
    bgBloomY: null,
    bgComp: null,
    rtW: 0,
    rtH: 0,
    bgW: 0,
    bgH: 0,
    thW: 0,
    thH: 0,
    bgCamKey: '',
    bgLastTime: 0,
    inFlight: 0,
    isMobile: false,
    isApple: false,
    isAndroid: false,
    adapterName: '',
    lastView: null, // 着水判定に使う、直前に描いた視点
    profile: 'pc', // 'pc' / 'ios' / 'android'
    ownVeg: false, // 植物・魚を同じGPU接続の専用レンダラーで描く端末 (iOS系・Android)
    safeMode: false,
    watchFrom: 0,
    disabled: false,
    lostTimes: new Array(),
    paintedFrames: 0,
    firstPaintTime: 0,
    bootWatching: false,
    firstFramePainted: false,
    warmupTimer: null,
    threeFrameCounter: 0,
    threeLastSpot: -1,
    threeHasValidTex: false,
    threeCamKey: '',
    spot5WaitStart: 0
  };

  /* 起動監視: 描画開始直後にページごと落ちた場合だけ、次回を木なしの軽量表示で始める (モバイル専用) */
  var bootGuard = {
    KEY: 'nogaminFishingGpuBoot_v21',
    SAFE_MS: 24 * 60 * 60 * 1000,
    STABLE_MS: 30000,
    read: function() {
      try { return JSON.parse(window.localStorage.getItem(this.KEY) || 'null') || {}; } catch (e) { return {}; }
    },
    write: function(o) {
      try { window.localStorage.setItem(this.KEY, JSON.stringify(o)); } catch (e) {}
    },
    begin: function() {
      if (gpu.bootWatching) return;
      var rec = this.read();
      var now = Date.now();
      var safeUntil = Number(rec.safeUntil) || 0;
      var lowUntil = Number(rec.lowUntil) || 0;
      if (rec.booting && now - Number(rec.t || 0) < 10 * 60 * 1000) {
        // 高画質中に落ちた場合は木を残し、画質だけを標準へ下げる
        // 1回目は画質だけ下げる。下げた状態で再び落ちた時だけ、30分間だけ植物を省く
        if (rec.hq || lowUntil <= now) lowUntil = now + this.SAFE_MS;
        else safeUntil = Math.min(now + 30 * 60 * 1000, now + this.SAFE_MS);
      }
      safeUntil = Math.min(safeUntil, now + 30 * 60 * 1000);
      if (safeUntil > now) { gpu.safeMode = true; iosDiag('植物を省略中', '前回の描画が2回続けて異常終了したため、30分間だけ植物なしで表示します'); }
      if (lowUntil > now) iosQ.forcedLow = true;
      gpu.bootWatching = true;
      this.write({ booting: true, t: now, safeUntil: safeUntil, lowUntil: lowUntil, hq: false });
    },
    noteQuality: function(hq) {
      var rec = this.read();
      rec.hq = hq;
      // 画質を上げた直後は、安定確認が済むまで監視を延長する
      if (hq && gpu.ownVeg) { rec.booting = true; rec.t = Date.now(); gpu.bootWatching = true; gpu.watchFrom = performance.now(); }
      this.write(rec);
    },
    lowQualityFor24h: function() {
      var rec = this.read();
      rec.lowUntil = Date.now() + this.SAFE_MS; rec.hq = false;
      iosQ.forcedLow = true; iosQ.tier = 0;
      this.write(rec);
    },
    // 正常終了・画面切替・安定稼働時は監視を解除する (クラッシュ時は呼ばれない)
    end: function() {
      if (!gpu.bootWatching) return;
      gpu.bootWatching = false;
      var last = this.read();
      this.write({ booting: false, t: Date.now(), safeUntil: Number(last.safeUntil) || 0, lowUntil: Number(last.lowUntil) || 0, hq: false });
    }
  };
  window.addEventListener('pagehide', function() { bootGuard.end(); });
  document.addEventListener('visibilitychange', function() { if (document.hidden) bootGuard.end(); });
  window.resetNogaminFishingSafeMode = function() {
    bootGuard.write({});
    iosQ.forcedLow = false;
    iosQ.caps = {};
    gpu.safeMode = false;
    gpu.disabled = false;
    gpu.lostTimes = new Array();
  };

  // GPU停止時: 1回目は木なしで復帰、60秒以内に2回目が起きたら再初期化を止めて繰り返しクラッシュを防ぐ
  function handleDeviceLost(device, info) {
    if (gpu.device && gpu.device !== device) return;
    var planned = Boolean(info && info.reason === 'destroyed');
    resetGpuState();
    if (planned) return;
    console.warn('WebGPU device lost:', info && info.message);
    if (gpu.ownVeg) iosDiag('GPU停止 (device lost)', (info && (info.reason + ' ' + info.message)) || 'unknown');
    var firstLoss = gpu.ownVeg && !gpu.lostTimes.some(function(t) { return performance.now() - t < 60000; });
    if (gpu.isApple && iosQ.tier > 0 || firstLoss) {
      gpu.lostTimes.push(performance.now());
      // 高画質が原因とみなし、木を残したまま標準画質で復帰する
      bootGuard.lowQualityFor24h();
      return;
    }
    var now = performance.now();
    gpu.lostTimes = gpu.lostTimes.filter(function(t) { return now - t < 60000; });
    gpu.lostTimes.push(now);
    if (gpu.isMobile) {
      gpu.safeMode = true;
      threeLayer.dispose();
    }
    if (gpu.lostTimes.length >= 2) {
      gpu.disabled = true;
      if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(true, 'GPUが停止しました。ページを再読み込みしてください');
    }
  }

  function resetGpuState() {
    if (gpu.warmupTimer) { clearTimeout(gpu.warmupTimer); gpu.warmupTimer = null; }
    if (gpu.hdrBgTex) { gpu.hdrBgTex.destroy(); gpu.hdrBgTex = null; }
    if (gpu.hdrMergedTex) { gpu.hdrMergedTex.destroy(); gpu.hdrMergedTex = null; }
    if (gpu.bloomTexA) { gpu.bloomTexA.destroy(); gpu.bloomTexA = null; }
    if (gpu.bloomTexB) { gpu.bloomTexB.destroy(); gpu.bloomTexB = null; }
    if (gpu.threeTex) { gpu.threeTex.destroy(); gpu.threeTex = null; }
    if (gpu.fallbackThreeTex) { gpu.fallbackThreeTex.destroy(); gpu.fallbackThreeTex = null; }
    if (gpu.tetraTex) { gpu.tetraTex.destroy(); gpu.tetraTex = null; }
    gpu.bgOverlay = null;
    gpu.bgOverlayDummy = null;
    gpu.ready = false;
    gpu.initStarted = false;
    gpu.device = null;
    gpu.ctx = null;
    gpu.pipelineCache.clear();
    gpu.pendingSpots.clear();
    gpu.rtW = 0;
    gpu.rtH = 0;
    gpu.bgW = 0;
    gpu.bgH = 0;
    gpu.thW = 0;
    gpu.thH = 0;
    gpu.bgCamKey = '';
    gpu.inFlight = 0;
    iosVeg.release();
    iosReal.release();
    abyssGeo.release();
    pierGeo.release();
    landGeo.release();
    bayGeo.release();
    gpu.paintedFrames = 0;
    gpu.firstPaintTime = 0;
    gpu.bakeSpotLoaded = -1;
    gpu.firstFramePainted = false;
    gpu.threeFrameCounter = 0;
    gpu.threeLastSpot = -1;
    gpu.threeHasValidTex = false;
    gpu.threeCamKey = '';
    gpu.spot5WaitStart = 0;
  }

  function ensureBakeUploaded(spotKey) {
    if (!gpu.device || !gpu.bakeTex || gpu.bakeSpotLoaded === spotKey) return;
    var bBytes = bakeMgr.getSpotBakeBytes(spotKey);
    gpu.device.queue.writeTexture(
      { texture: gpu.bakeTex },
      bBytes,
      { bytesPerRow: BAKE_SIZE * 4, rowsPerImage: BAKE_SIZE },
      new Array(BAKE_SIZE, BAKE_SIZE, 1)
    );
    gpu.bakeSpotLoaded = spotKey;
  }

  function ensureRenderTargets(outW, outH, bgW, bgH, thW, thH) {
    if (gpu.rtW === outW && gpu.rtH === outH && gpu.bgW === bgW && gpu.bgH === bgH && gpu.thW === thW && gpu.thH === thH) return;
    if (gpu.hdrBgTex) gpu.hdrBgTex.destroy();
    if (gpu.hdrMergedTex) gpu.hdrMergedTex.destroy();
    if (gpu.bloomTexA) gpu.bloomTexA.destroy();
    if (gpu.bloomTexB) gpu.bloomTexB.destroy();
    if (gpu.threeTex) gpu.threeTex.destroy();

    gpu.rtW = outW;
    gpu.rtH = outH;
    gpu.bgW = bgW;
    gpu.bgH = bgH;
    gpu.thW = thW;
    gpu.thH = thH;
    gpu.bgCamKey = '';
    gpu.threeCamKey = '';
    gpu.threeHasValidTex = false;
    var bw = Math.max(1, bgW >> 1);
    var bh = Math.max(1, bgH >> 1);
    var dev = gpu.device;
    var rtUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    var extUsage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;

    gpu.hdrBgTex = dev.createTexture({ size: new Array(bgW, bgH, 1), format: 'rgba16float', usage: rtUsage });
    gpu.hdrMergedTex = dev.createTexture({ size: new Array(outW, outH, 1), format: 'rgba16float', usage: rtUsage });
    gpu.bloomTexA = dev.createTexture({ size: new Array(bw, bh, 1), format: 'rgba16float', usage: rtUsage });
    gpu.bloomTexB = dev.createTexture({ size: new Array(bw, bh, 1), format: 'rgba16float', usage: rtUsage });
    gpu.threeTex = dev.createTexture({ size: new Array(thW, thH, 1), format: 'rgba8unorm-srgb', usage: extUsage });

    gpu.hdrBgView = gpu.hdrBgTex.createView();
    gpu.hdrMergedView = gpu.hdrMergedTex.createView();
    gpu.bloomViewA = gpu.bloomTexA.createView();
    gpu.bloomViewB = gpu.bloomTexB.createView();
    gpu.threeView = gpu.threeTex.createView();

    gpu.bgOverlay = dev.createBindGroup({
      layout: gpu.overlayBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: gpu.uniformBuf } },
        { binding: 1, resource: gpu.hdrBgView },
        { binding: 2, resource: gpu.noiseTex.createView() },
        { binding: 3, resource: gpu.noiseSamp },
        { binding: 4, resource: gpu.threeView },
        { binding: 5, resource: gpu.linSamp }
      )
    });
    gpu.bgOverlayDummy = dev.createBindGroup({
      layout: gpu.overlayBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: gpu.uniformBuf } },
        { binding: 1, resource: gpu.hdrBgView },
        { binding: 2, resource: gpu.noiseTex.createView() },
        { binding: 3, resource: gpu.noiseSamp },
        { binding: 4, resource: gpu.fallbackThreeTex.createView() },
        { binding: 5, resource: gpu.linSamp }
      )
    });
    gpu.bgBloomX = dev.createBindGroup({
      layout: gpu.postBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: gpu.uniformBuf } },
        { binding: 1, resource: gpu.hdrMergedView },
        { binding: 2, resource: gpu.hdrMergedView },
        { binding: 3, resource: gpu.linSamp }
      )
    });
    gpu.bgBloomY = dev.createBindGroup({
      layout: gpu.postBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: gpu.uniformBuf } },
        { binding: 1, resource: gpu.bloomViewA },
        { binding: 2, resource: gpu.bloomViewA },
        { binding: 3, resource: gpu.linSamp }
      )
    });
    gpu.bgComp = dev.createBindGroup({
      layout: gpu.postBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: gpu.uniformBuf } },
        { binding: 1, resource: gpu.hdrMergedView },
        { binding: 2, resource: gpu.bloomViewB },
        { binding: 3, resource: gpu.linSamp }
      )
    });
  }

  function scheduleNextIdleWarmup(delayMs) {
    if (gpu.warmupTimer) { clearTimeout(gpu.warmupTimer); gpu.warmupTimer = null; }
    if (!gpu.ready || !gpu.device || !gpu.mainLayout) return;
    // モバイルは未使用マップの先行コンパイルを行わない (起動直後のメモリ圧迫・クラッシュ防止)
    if (gpu.isMobile) return;
    gpu.warmupTimer = setTimeout(function() {
      gpu.warmupTimer = null;
      if (!gpu.ready || !gpu.device || document.hidden) return;
      if (gpu.pendingSpots.size >= 2) { scheduleNextIdleWarmup(200); return; }
      var started = 0;
      var wi = 0;
      for (wi = 0; wi < WARMUP_SPOT_ORDER.length; wi++) {
        var cand = WARMUP_SPOT_ORDER.at(wi);
        if (!gpu.pipelineCache.has(cand) && !gpu.pendingSpots.has(cand)) {
          ensureSpotPipelineAsync(cand, true);
          started++;
          if (started >= 2) break;
        }
      }
      if (started > 0) scheduleNextIdleWarmup(180);
    }, delayMs);
  }

  function ensureSpotPipelineAsync(spotKey, isWarmup) {
    if (!gpu.device || !gpu.mainLayout) return;
    if (gpu.pipelineCache.has(spotKey) || gpu.pendingSpots.has(spotKey)) return;
    gpu.pendingSpots.add(spotKey);
    var spotMod = gpu.device.createShaderModule({ label: 'spot_' + spotKey, code: buildSpotWgsl(spotKey) });
    if (spotMod.getCompilationInfo) {
      spotMod.getCompilationInfo().then(function(info) {
        var mi = 0;
        for (mi = 0; mi < info.messages.length; mi++) {
          if (info.messages.at(mi).type === 'error') console.error('WGSL spot_' + spotKey + ' error:', info.messages.at(mi));
        }
      });
    }
    gpu.device.createRenderPipelineAsync({
      layout: spotKey === 8 ? abyssGeo.layout : (spotKey === 0 ? pierGeo.layout : (spotKey === 4 ? landGeo.layout : (spotKey === 6 ? bayGeo.layout : gpu.mainLayout))),
      vertex: { module: spotMod, entryPoint: 'vs_main' },
      fragment: { module: spotMod, entryPoint: 'fs_main', targets: new Array({ format: 'rgba16float' }) },
      primitive: { topology: 'triangle-list' }
    }).then(function(pipe) {
      var own = spotKey === 4 ? landGeo : (spotKey === 6 ? bayGeo : null);
      return own ? own.prepare(spotMod).then(function() { return pipe; }) : pipe;
    }).then(function(pipe) {
      gpu.pendingSpots.delete(spotKey);
      if (!gpu.device) return;
      if (gpu.pipelineCache.size >= (gpu.isMobile ? 3 : 12)) {
        var oldestKey = gpu.pipelineCache.keys().next().value;
        gpu.pipelineCache.delete(oldestKey);
      }
      gpu.pipelineCache.set(spotKey, pipe);
      if (spotKey === 8) abyssGeo.makeStatic(spotMod);
      if (spotKey === 0) pierGeo.makePipe(spotMod);
      if (gpu.firstFramePainted) scheduleNextIdleWarmup(650);
    }).catch(function(err) {
      gpu.pendingSpots.delete(spotKey);
      console.error('WebGPU spot pipeline failed:', spotKey, err);
      if (gpu.ownVeg) iosDiag('背景pipeline失敗 SPOT ' + spotKey, err); else dbg.err('背景pipeline失敗 SPOT ' + spotKey, err);
      if (!isWarmup && gpu.activeSpotKey === spotKey && typeof window.setFishingGpuLoading === 'function') {
        window.setFishingGpuLoading(false);
      }
    });
  }

  async function initWebGpuCore(canvas, initialSpotIdx) {
    var hideLoad = function() {
      if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(false);
    };
    if (!navigator.gpu) {
      console.warn('WebGPU not supported.');
      hideLoad();
      return;
    }
    var adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) { hideLoad(); return; }
    var ai = adapter.info || {}; gpu.adapterName = 'GPU: ' + new Array(ai.vendor, ai.architecture, ai.device, ai.description).filter(Boolean).join(' ');
    var device = null;
    // PCで対応していれば、GPUの実処理時間を測る機能を有効にする (デバッグ表示用)
    if (detectProfile() === 'pc' && adapter.features && adapter.features.has('timestamp-query')) {
      try { device = await adapter.requestDevice({ requiredFeatures: new Array('timestamp-query') }); } catch (eTs) { device = null; adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) || adapter; }
    }
    if (!device) device = await adapter.requestDevice();
    device.addEventListener('uncapturederror', function(ev) { if (gpu.ownVeg) iosDiag('GPU検証エラー', ev.error); else dbg.err('GPU検証エラー', ev.error); });
    device.lost.then(function(info) { handleDeviceLost(device, info); });
    var ctx = canvas.getContext('webgpu');
    if (!ctx) { hideLoad(); return; }
    var format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device: device, format: format, alphaMode: 'opaque' });

    var initSpotKey = clampNum(Math.round(Number(initialSpotIdx) || 0), 0, 10);
    gpu.profile = detectProfile();
    var isMobInit = gpu.profile !== 'pc';
    gpu.isMobile = isMobInit;
    gpu.isApple = gpu.profile === 'ios';
    gpu.isAndroid = gpu.profile === 'android';
    gpu.ownVeg = gpu.isApple || gpu.isAndroid;
    if (isMobInit) bootGuard.begin();
    // Three.js は PC=WebGPURenderer / モバイル=軽量WebGLRenderer で有効マップのみ遅延ロード
    // iPad/iPhone は背景が安定してから読み込む (render側で開始)
    if (getPreset(initSpotKey).useThreeLayer && !gpu.isApple && !gpu.safeMode) {
      threeLayer.loadDeps(isMobInit);
    }
    var mainMod = device.createShaderModule({ label: 'main_' + initSpotKey, code: buildSpotWgsl(initSpotKey) });
    if (mainMod.getCompilationInfo) {
      mainMod.getCompilationInfo().then(function(info) {
        var mi = 0;
        for (mi = 0; mi < info.messages.length; mi++) {
          if (info.messages.at(mi).type === 'error') console.error('WGSL main error:', info.messages.at(mi));
        }
      });
    }
    var overlayMod = device.createShaderModule({ label: 'overlay', code: OVERLAY_WGSL_SRC });
    if (overlayMod.getCompilationInfo) {
      overlayMod.getCompilationInfo().then(function(info) {
        var oi = 0;
        for (oi = 0; oi < info.messages.length; oi++) {
          if (info.messages.at(oi).type === 'error') console.error('WGSL overlay error:', info.messages.at(oi));
        }
      });
    }
    var postMod = device.createShaderModule({ label: 'post', code: POST_WGSL_SRC });
    if (postMod.getCompilationInfo) {
      postMod.getCompilationInfo().then(function(info) {
        var pi = 0;
        for (pi = 0; pi < info.messages.length; pi++) {
          if (info.messages.at(pi).type === 'error') console.error('WGSL post error:', info.messages.at(pi));
        }
      });
    }

    var noiseBytes = bakeMgr.getNoiseBytes();
    var noiseTex = device.createTexture({ size: new Array(NOISE_SIZE, NOISE_SIZE, 1), format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: noiseTex }, noiseBytes, { bytesPerRow: NOISE_SIZE * 4, rowsPerImage: NOISE_SIZE }, new Array(NOISE_SIZE, NOISE_SIZE, 1));
    var noiseSamp = device.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear' });

    var bakeTex = device.createTexture({ size: new Array(BAKE_SIZE, BAKE_SIZE, 1), format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    var fallbackThreeTex = device.createTexture({ size: new Array(1, 1, 1), format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: fallbackThreeTex }, new Uint8Array(new Array(0, 0, 0, 0)), { bytesPerRow: 4, rowsPerImage: 1 }, new Array(1, 1, 1));
    var linSamp = device.createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', magFilter: 'linear', minFilter: 'linear' });
    var uniformBuf = device.createBuffer({ size: UNIFORM_BYTE_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    var tetraGridData = bakeMgr.getTetraGrid();
    var tetraTexBytes = new Uint16Array(64 * 64 * 64);
    var ti = 0;
    for (ti = 0; ti < tetraGridData.length; ti++) tetraTexBytes[ti] = toHalfFloat(tetraGridData[ti]);
    var tetraTex = device.createTexture({ size: new Array(64, 64, 64), dimension: '3d', format: 'r16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    device.queue.writeTexture({ texture: tetraTex }, tetraTexBytes, { bytesPerRow: 128, rowsPerImage: 64 }, new Array(64, 64, 64));

    var mainBgl = device.createBindGroupLayout({
      entries: new Array(
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '3d' } }
      )
    });
    var mainLayout = device.createPipelineLayout({ bindGroupLayouts: new Array(mainBgl) });
    var abyssLayout = abyssGeo.setup(device, mainBgl);
    var pierLayout = pierGeo.setup(device, mainBgl);
    var landLayout = landGeo.setup(device, mainBgl);
    var bayLayout = bayGeo.setup(device, mainBgl);

    var overlayBgl = device.createBindGroupLayout({
      entries: new Array(
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }
      )
    });
    var overlayLayout = device.createPipelineLayout({ bindGroupLayouts: new Array(overlayBgl) });

    var postBgl = device.createBindGroupLayout({
      entries: new Array(
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }
      )
    });
    var postLayout = device.createPipelineLayout({ bindGroupLayouts: new Array(postBgl) });

    var pipes = await Promise.all(new Array(
      device.createRenderPipelineAsync({
        layout: initSpotKey === 8 ? abyssLayout : (initSpotKey === 0 ? pierLayout : (initSpotKey === 4 ? landLayout : (initSpotKey === 6 ? bayLayout : mainLayout))),
        vertex: { module: mainMod, entryPoint: 'vs_main' },
        fragment: { module: mainMod, entryPoint: 'fs_main', targets: new Array({ format: 'rgba16float' }) },
        primitive: { topology: 'triangle-list' }
      }),
      device.createRenderPipelineAsync({
        layout: overlayLayout,
        vertex: { module: overlayMod, entryPoint: 'vs_main' },
        fragment: { module: overlayMod, entryPoint: 'fs_overlay', targets: new Array({ format: 'rgba16float' }) },
        primitive: { topology: 'triangle-list' }
      }),
      device.createRenderPipelineAsync({
        layout: postLayout,
        vertex: { module: postMod, entryPoint: 'vs_main' },
        fragment: { module: postMod, entryPoint: 'fs_bloom_x', targets: new Array({ format: 'rgba16float' }) },
        primitive: { topology: 'triangle-list' }
      }),
      device.createRenderPipelineAsync({
        layout: postLayout,
        vertex: { module: postMod, entryPoint: 'vs_main' },
        fragment: { module: postMod, entryPoint: 'fs_bloom_y', targets: new Array({ format: 'rgba16float' }) },
        primitive: { topology: 'triangle-list' }
      }),
      device.createRenderPipelineAsync({
        layout: postLayout,
        vertex: { module: postMod, entryPoint: 'vs_main' },
        fragment: { module: postMod, entryPoint: 'fs_comp', targets: new Array({ format: format }) },
        primitive: { topology: 'triangle-list' }
      })
    ));

    var mainBindGroup = device.createBindGroup({
      layout: mainBgl,
      entries: new Array(
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: noiseTex.createView() },
        { binding: 2, resource: noiseSamp },
        { binding: 3, resource: bakeTex.createView() },
        { binding: 4, resource: linSamp },
        { binding: 5, resource: tetraTex.createView() }
      )
    });

    gpu.device = device;
    gpu.ctx = ctx;
    gpu.canvas = canvas;
    gpu.format = format;
    gpu.uniformBuf = uniformBuf;
    gpu.noiseTex = noiseTex;
    gpu.noiseSamp = noiseSamp;
    gpu.bakeTex = bakeTex;
    gpu.fallbackThreeTex = fallbackThreeTex;
    gpu.tetraTex = tetraTex;
    gpu.linSamp = linSamp;
    gpu.mainBgl = mainBgl;
    gpu.mainLayout = mainLayout;
    gpu.mainBindGroup = mainBindGroup;
    gpu.overlayBgl = overlayBgl;
    gpu.overlayPipe = pipes.at(1);
    gpu.postBgl = postBgl;
    gpu.bloomXPipe = pipes.at(2);
    gpu.bloomYPipe = pipes.at(3);
    gpu.compPipe = pipes.at(4);
    gpu.pipelineCache.clear();
    gpu.pendingSpots.clear();
    gpu.pipelineCache.set(initSpotKey, pipes.at(0));
    if (initSpotKey === 8) abyssGeo.makeStatic(mainMod);
    if (initSpotKey === 0) pierGeo.makePipe(mainMod);
    if (initSpotKey === 4) await landGeo.prepare(mainMod);
    if (initSpotKey === 6) await bayGeo.prepare(mainMod);
    gpu.ready = true;
    ensureBakeUploaded(initSpotKey);
    scheduleNextIdleWarmup(40);
  }

  /* ==========================================================================
   * 10. 公開エントリポイント
   * ========================================================================== */
  window.warmupNogaminFishingWebGPU = function(canvas, spotIdx) {
    if (!canvas || gpu.initStarted || gpu.disabled) return;
    gpu.initStarted = true;
    initWebGpuCore(canvas, spotIdx).catch(function(err) {
      console.error('WebGPU unified warmup failed:', err);
      if (gpu.ownVeg) iosDiag('初期化失敗', err);
      gpu.initStarted = false;
    });
  };

  window.disposeNogaminFishingWebGPU = function() {
    bootGuard.end();
    resetGpuState();
    // PC: Three.jsは同じページ内で描画装置を作り直すと環境光の生成で必ず失敗するため、破棄せず次の入場で使い回す
    if (gpu.ownVeg) threeLayer.dispose();
  };

  window.renderNogaminFishingWebGPU = function(canvas, params) {
    if (!canvas || !params) return;
    var spotKey = clampNum(Math.round(Number(params.spotIdx) || 0), 0, 10);
    gpu.activeSpotKey = spotKey;

    if (gpu.disabled) return;
    if (!gpu.initStarted) {
      gpu.initStarted = true;
      if (typeof window.setFishingGpuLoading === 'function') {
        window.setFishingGpuLoading(true, '統合WebGPUエンジンを初期化中…');
      }
      initWebGpuCore(canvas, spotKey).catch(function(err) {
        console.error('WebGPU unified init failed:', err);
        if (gpu.ownVeg) iosDiag('初期化失敗', err);
        if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(false);
      });
      return;
    }
    if (!gpu.ready || !gpu.device || !gpu.ctx) return;

    var activePipe = gpu.pipelineCache.get(spotKey);
    if (!activePipe) {
      ensureSpotPipelineAsync(spotKey, false);
      if (typeof window.setFishingGpuLoading === 'function') {
        window.setFishingGpuLoading(true, '釣り場シェーダーを最適化中…');
      }
      return;
    }
    // LRU更新
    gpu.pipelineCache.delete(spotKey);
    gpu.pipelineCache.set(spotKey, activePipe);

    if (gpu.canvas !== canvas) {
      gpu.ctx = canvas.getContext('webgpu');
      if (!gpu.ctx) return;
      gpu.ctx.configure({ device: gpu.device, format: gpu.format, alphaMode: 'opaque' });
      gpu.canvas = canvas;
    }

    var isMobileOrTabletGpu = gpu.profile !== 'pc'; // 画面幅では判定しない (PCの狭い枠がスマホ扱いになるのを防ぐ)
    var cssW = (params.cssW > 15) ? params.cssW : (canvas.clientWidth || 420);
    var cssH = (params.cssH > 15) ? params.cssH : (canvas.clientHeight || 270);
    var hq = gpu.ownVeg ? iosQ.get() : null;
    var dprOut = Math.min(window.devicePixelRatio || 1, hq ? hq.dpr : (isMobileOrTabletGpu ? 1.15 : 1.25));
    var outW = Math.max(1, Math.round(cssW * dprOut));
    var outH = Math.max(1, Math.round(cssH * dprOut));
    var maxOutPixels = hq ? hq.out : isMobileOrTabletGpu ? (768 * 432) : (1600 * 900);
    if (outW * outH > maxOutPixels) {
      var fitOut = Math.sqrt(maxOutPixels / (outW * outH));
      outW = Math.max(1, Math.round(outW * fitOut));
      outH = Math.max(1, Math.round(outH * fitOut));
    }
    var bgW = outW;
    var bgH = outH;
    var maxBgPixels = hq ? hq.bg : isMobileOrTabletGpu ? (448 * 252) : (800 * 450);
    // SPOT 8: 地形探しの廃止で浮いた分を背景の解像度へ回す。植物・魚の層の大きさ(thW)は変えない
    var fit8 = Math.min(1.0, Math.sqrt(maxBgPixels / (outW * outH)));
    var layW = Math.max(1, Math.round(outW * fit8)); var layH = Math.max(1, Math.round(outH * fit8));
    var woods = spotKey === 8 || spotKey === 4; // 写実的な木を別に描くマップ
    var tuned = woods || spotKey === 0 || spotKey === 6; // 負荷に応じて自動調整するマップ
    if (tuned) maxBgPixels = pace.of('px') * pace.of('px') * (hq ? (iosQ.forcedLow || (gpu.isAndroid && iosQ.tier === 0) ? hq.bg : hq.bg8) : abyssQ.px(isMobileOrTabletGpu));
    else abyssQ.leave();
    if (bgW * bgH > maxBgPixels) {
      var fitBg = Math.sqrt(maxBgPixels / (bgW * bgH));
      bgW = Math.max(1, Math.round(bgW * fitBg));
      bgH = Math.max(1, Math.round(bgH * fitBg));
    }
    if (canvas.width !== outW || canvas.height !== outH) {
      canvas.width = outW;
      canvas.height = outH;
    }
    if (document.hidden) return;
    // SPOT 5 モバイル: GPU処理が2フレーム分たまったら描画を見送り、操作への遅延蓄積を防ぐ
    if (gpu.ownVeg) iosQ.step(spotKey, gpu.paintedFrames < 12 || (getPreset(spotKey).useThreeLayer && !gpu.safeMode && !threeLayer.failed && !iosVeg.failed && !gpu.threeHasValidTex));
    if (tuned && !gpu.ownVeg) abyssQ.step(isMobileOrTabletGpu, gpu.paintedFrames < 60 || !gpu.firstFramePainted, spotKey);
    pace.step(spotKey, !gpu.firstFramePainted || (woods && iosReal.waiting(spotKey)));
    if ((spotKey === 5 || tuned || gpu.ownVeg) && gpu.inFlight >= (isMobileOrTabletGpu ? 2 : 3)) return;

    var swapView = null;
    try {
      swapView = gpu.ctx.getCurrentTexture().createView();
    } catch (eTex) {
      resetGpuState();
      return;
    }

    // SPOT 5 モバイル: 重い背景WGSLは低解像度のまま、軽い植生層だけ出力解像度で描きドット感を抑える
    var isLite5 = spotKey === 5 && isMobileOrTabletGpu;
    // iOS系は1.4倍で描いて縮小合成し、なめらか処理(MSAA)の代わりにする
    var ssK = hq ? hq.ss : 1.0;
    if (woods) ssK = ssK * pace.of('layer');
    var thW = (isLite5 || gpu.ownVeg) ? Math.round(outW * ssK) : (woods ? Math.round(outW * ssK) : layW);
    var thH = (isLite5 || gpu.ownVeg) ? Math.round(outH * ssK) : (woods ? Math.round(outH * ssK) : layH);
    ensureRenderTargets(outW, outH, bgW, bgH, thW, thH);
    ensureBakeUploaded(spotKey);

    params.isMobile = isMobileOrTabletGpu;
    var env = bakeMgr.computeEnvState(params, outW, outH);
    if (tuned) pace.hold(env);
    gpu.lastView = { spot: spotKey, x: env.camX, y: env.camY, z: env.camZ, yaw: env.camPanYaw, pitch: env.basePitch, fov: env.fovScale };
    var native8 = woods && iosReal.nativeOn(spotKey);
    if (spotKey === 6) bayGeo.plan(env, bgW, bgH);
    bakeMgr.uData[115] = native8 ? (spotKey === 4 ? 2.0 : 1.0) : 0.0;
    gpu.device.queue.writeBuffer(gpu.uniformBuf, 0, bakeMgr.uData);

    // Stage ②: Three.js 魚群・植生・遮蔽レンダリング → 有効マップのみ遅延ロード (PC:30fps / モバイル:WebGLRenderer 15fps間引き)
    // iOS系: Three.jsの描画は使わず、全対象マップを専用レンダラー(iosVeg)で描く
    var useThree = Boolean(env.preset && env.preset.useThreeLayer) && !gpu.safeMode;
    var threeStartOk = !gpu.isApple || (gpu.paintedFrames >= 12 && performance.now() - gpu.firstPaintTime > 900);
    var threeRendered = false; var plantNow = false;
    if (useThree) {
      if (!threeLayer.started && !threeLayer.failed && threeStartOk) {
        threeLayer.loadDeps(isMobileOrTabletGpu);
      }
      var threeInterval = isMobileOrTabletGpu ? (spotKey === 5 ? 3 : (gpu.ownVeg ? 2 : 4)) : 2;
      var threeTick = (gpu.threeLastSpot !== spotKey) || !gpu.threeHasValidTex || ((gpu.threeFrameCounter % threeInterval) === 0);
      if (woods && gpu.threeLastSpot === spotKey && gpu.threeHasValidTex) threeTick = performance.now() - pace.plantAt >= pace.of('plantMs') - 6;
      // SPOT 5: 視点が動いたフレームは必ず背景と同時に描画し、植生の遅れ・滑りをゼロにする
      var camKey5 = env.camX.toFixed(4) + '_' + env.camY.toFixed(4) + '_' + env.camPanYaw.toFixed(5) + '_' + env.basePitch.toFixed(5);
      var needThreeUpdate = threeTick || ((spotKey === 5 || woods || gpu.ownVeg) && gpu.threeCamKey !== camKey5);
      env.threeTick = threeTick;
      gpu.threeFrameCounter = gpu.threeFrameCounter + 1;
      if (needThreeUpdate && threeLayer.ready && threeLayer.updateAndRender(env, thW, thH)) {
        try {
          if (gpu.ownVeg) {
            if (!iosVeg.drawn) throw new Error('iosVeg not ready');
          } else {
            gpu.device.queue.copyExternalImageToTexture(
              { source: threeLayer.canvas },
              { texture: gpu.threeTex, premultipliedAlpha: native8 },
              new Array(thW, thH)
            );
          }
          pace.plantAt = performance.now(); pace.plantN++; plantNow = true;
          gpu.threeLastSpot = spotKey;
          gpu.threeCamKey = camKey5;
          gpu.threeHasValidTex = true;
          threeRendered = true;
        } catch (eCopy) {
          gpu.threeHasValidTex = false;
          threeRendered = false;
        }
      } else if (gpu.threeLastSpot === spotKey && gpu.threeHasValidTex) {
        // 奇数フレームでは直前の gpu.threeTex を再利用して転送負荷を半減
        threeRendered = true;
      }
    } else {
      gpu.threeHasValidTex = false;
    }

    // Stage ① → ③ → ④a → ④b → ④c
    var enc = gpu.device.createCommandEncoder();
    dbg.frame();

    // SPOT 5 モバイル: 視点静止中の背景は約30fpsで更新し、前回結果を再利用 (竿・ウキ・雨は毎フレーム)
    var camKeyBg = env.camX.toFixed(4) + '_' + env.camY.toFixed(4) + '_' + env.camPanYaw.toFixed(5) + '_' + env.basePitch.toFixed(5);
    var nowBg = performance.now();
    var bg30 = isLite5 || gpu.ownVeg || tuned;
    var needBg = !bg30 || gpu.bgCamKey !== camKeyBg + '_' + spotKey || (nowBg - gpu.bgLastTime) >= (tuned ? pace.of(spotKey === 8 ? 'bgMs' : (spotKey === 6 ? 'bg6Ms' : 'bg0Ms')) - 1 : 30);
    if (woods && needBg && plantNow && gpu.bgCamKey === camKeyBg + '_' + spotKey && nowBg - gpu.bgLastTime < 40) needBg = false; // 植物を描いたフレームでは水を次へ回す
    if (needBg) pace.bgN++;
    if (needBg) {
      gpu.bgCamKey = bg30 ? camKeyBg + '_' + spotKey : '';
      gpu.bgLastTime = nowBg;
      var geoBind = spotKey === 8 ? abyssGeo.pass(enc, bgW, bgH, env) : null;
      var pierBind = spotKey === 0 ? pierGeo.pass(enc, bgW, bgH, env) : null;
      var landBind = spotKey === 4 ? landGeo.pass(enc, bgW, bgH, env) : null;
      var bayBind = spotKey === 6 ? bayGeo.pass(enc) : null;
      var p1 = enc.beginRenderPass(dbg.timed({
        colorAttachments: new Array({
          view: gpu.hdrBgView,
          clearValue: { r: 0.02, g: 0.14, b: 0.28, a: 1550.0 },
          loadOp: 'clear', storeOp: 'store'
        })
      }, 1));
      p1.setPipeline(activePipe);
      p1.setBindGroup(0, landBind ? landGeo.bind0 : (bayBind ? bayGeo.bind0 : gpu.mainBindGroup));
      if (bayBind) { p1.setBindGroup(1, bayGeo.bindS); p1.setBindGroup(2, bayBind); }
      if (landBind) { p1.setBindGroup(1, landGeo.bindH); p1.setBindGroup(2, landBind); }
      if (geoBind) { p1.setBindGroup(1, geoBind); p1.setBindGroup(2, abyssGeo.staticBind()); }
      if (pierBind) p1.setBindGroup(1, pierBind);
      p1.draw(6);
      if (pierBind || landBind || bayBind) pierFish.draw(p1, env, pierBind ? pierGeo : (landBind ? landGeo : bayGeo));
      p1.end();
    }

    var p2 = enc.beginRenderPass({
      colorAttachments: new Array({
        view: gpu.hdrMergedView,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear', storeOp: 'store'
      })
    });
    p2.setPipeline(gpu.overlayPipe);
    p2.setBindGroup(0, threeRendered ? gpu.bgOverlay : gpu.bgOverlayDummy);
    p2.draw(6);
    p2.end();

    var p3 = enc.beginRenderPass({
      colorAttachments: new Array({
        view: gpu.bloomViewA,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear', storeOp: 'store'
      })
    });
    p3.setPipeline(gpu.bloomXPipe);
    p3.setBindGroup(0, gpu.bgBloomX);
    p3.draw(6);
    p3.end();

    var p4 = enc.beginRenderPass({
      colorAttachments: new Array({
        view: gpu.bloomViewB,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear', storeOp: 'store'
      })
    });
    p4.setPipeline(gpu.bloomYPipe);
    p4.setBindGroup(0, gpu.bgBloomY);
    p4.draw(6);
    p4.end();

    var p5 = enc.beginRenderPass(dbg.timed({
      colorAttachments: new Array({
        view: swapView,
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
        loadOp: 'clear', storeOp: 'store'
      })
    }, 2));
    p5.setPipeline(gpu.compPipe);
    p5.setBindGroup(0, gpu.bgComp);
    p5.draw(6);
    p5.end();

    dbg.resolve(enc);
    gpu.device.queue.submit(new Array(enc.finish()));
    dbg.read(); dbg.paint();
    pace.painted();
    { // 全マップで計測する (デバッグ表示用)
      var flightAt = performance.now();
      iosQ.painted();
      var flightDev = gpu.device;
      var landed = function() { iosQ.lat(performance.now() - flightAt); pace.landed(performance.now() - flightAt); if (tuned) abyssQ.lat(performance.now() - flightAt); if (gpu.device === flightDev) gpu.inFlight = Math.max(0, gpu.inFlight - 1); };
      gpu.inFlight = gpu.inFlight + 1;
      flightDev.queue.onSubmittedWorkDone().then(landed, landed);
    }

    if (gpu.paintedFrames === 0) gpu.firstPaintTime = performance.now();
    gpu.paintedFrames = gpu.paintedFrames + 1;
    if (gpu.bootWatching && performance.now() - Math.max(gpu.firstPaintTime, gpu.watchFrom) > bootGuard.STABLE_MS) bootGuard.end();

    // SPOT 5: 植生の生成はロード画面中に済ませる (失敗時・12秒超過時は背景のみで開始)
    if (spotKey === 5 && gpu.spot5WaitStart === 0) gpu.spot5WaitStart = performance.now();
    var waitVeg5 = spotKey === 5 && useThree && !threeLayer.failed && (gpu.ownVeg ? !gpu.threeHasValidTex && !iosVeg.failed : !threeLayer.spot5VegCache) && (performance.now() - gpu.spot5WaitStart) < 12000;
    if (waitVeg5) {
      if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(true, '森と水辺を生成中…');
    } else if (useThree && !threeLayer.failed && iosReal.waiting(spotKey)) {
      if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(true, '植物を生成中…');
    } else if (!gpu.firstFramePainted) {
      gpu.firstFramePainted = true;
      if (typeof window.setFishingGpuLoading === 'function') window.setFishingGpuLoading(false);
      scheduleNextIdleWarmup(600);
    } else if (typeof window.setFishingGpuLoading === 'function') {
      window.setFishingGpuLoading(false);
    }
  };
})();
