import React from 'react'

import Layout from '../src/templates'
import Link from '../src/components/link'
import classes from '../src/styles/landing.module.sass'
import patternDefault from '../src/images/pattern_blue.png'
import overlayDefault from '../src/images/pattern_landing.png'

const capabilities = [
    ['stt', '语音识别'],
    ['tts', '语音合成'],
    ['llm', '语言模型'],
    ['realtimeAudio', '实时语音'],
    ['realtimeAudioVideo', '实时音视频'],
    ['vad', '语音活动检测'],
    ['turnDetection', '回合检测'],
    ['interruptionDetection', '打断检测'],
] as const

type Capability = (typeof capabilities)[number][0]

const plugins: { name: string; href: string; accent: string; supports: Capability[] }[] = [
    {
        name: '火山引擎',
        href: '/plugins/volcengine',
        accent: 'violet',
        supports: ['stt', 'tts', 'llm', 'realtimeAudio', 'realtimeAudioVideo'],
    },
    {
        name: '阿里云',
        href: '/plugins/aliyun',
        accent: 'cyan',
        supports: ['stt', 'tts', 'llm', 'realtimeAudio', 'realtimeAudioVideo'],
    },
    {
        name: 'Dify',
        href: '/plugins/dify',
        accent: 'green',
        supports: ['llm'],
    },
    {
        name: 'FlashTTS',
        href: '/plugins/flashtts',
        accent: 'orange',
        supports: ['tts'],
    },
    {
        name: 'DuplexJev',
        href: '/plugins/duplexjev-detectors',
        accent: 'green',
        supports: ['turnDetection', 'interruptionDetection'],
    },
    {
        name: 'FireRed VAD',
        href: '/plugins/firered-vad',
        accent: 'orange',
        supports: ['vad'],
    },
    {
        name: 'FSMN VAD',
        href: '/plugins/fsmn-vad',
        accent: 'cyan',
        supports: ['vad'],
    },
]

export default function Home() {
    const backgroundStyle = {
        '--landing-pattern': `url(${patternDefault.src})`,
        '--landing-overlay': `url(${overlayDefault.src})`,
    } as React.CSSProperties

    return (
        <Layout>
            <main className={classes['capability-home']} style={backgroundStyle}>
                <header className={classes['capability-heading']}>
                    <h1 id="capability-matrix-title">中文插件能力矩阵</h1>
                </header>

                <section
                    className={classes['matrix-shell']}
                    aria-labelledby="capability-matrix-title"
                >
                    <div
                        className={classes['matrix-scroll']}
                        role="region"
                        aria-label="插件能力，可横向滚动"
                        tabIndex={0}
                    >
                        <div className={classes['matrix']} role="table">
                            <div
                                className={`${classes['matrix-row']} ${classes['matrix-header']}`}
                                role="row"
                            >
                                <div role="columnheader">插件</div>
                                {capabilities.map(([capability, label]) => (
                                    <div role="columnheader" key={capability}>
                                        {label}
                                    </div>
                                ))}
                            </div>

                            {plugins.map((plugin, index) => (
                                <div
                                    className={`${classes['matrix-row']} ${
                                        classes[`accent-${plugin.accent}`]
                                    }`}
                                    role="row"
                                    key={plugin.name}
                                    style={{ '--row-index': index } as React.CSSProperties}
                                >
                                    <div role="rowheader">
                                        <Link
                                            to={plugin.href}
                                            noLinkLayout
                                            className={classes['plugin-link']}
                                        >
                                            {plugin.name}
                                            <span aria-hidden="true">↗</span>
                                        </Link>
                                    </div>

                                    {capabilities.map(([capability]) => {
                                        const supported = plugin.supports.includes(capability)
                                        return (
                                            <div role="cell" key={capability}>
                                                <span role="img" aria-label={supported ? '支持' : '不支持'}>
                                                    {supported ? '✅' : '❎'}
                                                </span>
                                            </div>
                                        )
                                    })}
                                </div>
                            ))}
                        </div>
                    </div>
                </section>
            </main>
        </Layout>
    )
}
