import { ArrowUpRight, BookOpen, Check, Database, GraduationCap, Terminal, Users } from "lucide-react";
import { GithubIcon, LinkedinIcon } from "../components/icons";
import { useData } from "../lib/DataContext";
import { useI18n } from "../i18n/useI18n";
import { useFormat } from "../lib/format";
import { site } from "../config/site";
import { Container, Disclosure, Reveal, SectionHeader } from "../components/ui";

export default function AboutPage() {
  const { meta } = useData();
  const { d, f } = useI18n();
  const fmt = useFormat();
  const passed = meta.validation.filter((v) => v.passed).length;
  const cmds = [
    "git clone https://github.com/WildFireForecast/wildfire_prediction_for_italy.git",
    "python -m venv .venv && .venv/bin/pip install -r requirements.txt",
    ".venv/bin/python website/scripts/export_data.py",
    "cd website && npm install && npm run dev",
  ];
  return (
    <div className="pb-10">
      <Container className="pb-6 pt-14 md:pt-20">
        <Reveal>
          <div className="eyebrow mb-4">{d.common.appName}</div>
          <h1 className="display text-[clamp(2.4rem,5.4vw,4.6rem)]">{d.about.title}</h1>
          <p className="mt-5 max-w-2xl text-[16px] leading-relaxed text-muted">{d.about.lead}</p>
        </Reveal>
      </Container>

      <Container className="py-12">
        <Reveal>
          <figure className="relative overflow-hidden rounded-3xl border border-line bg-surface p-8 md:p-12">
            <div aria-hidden="true" className="absolute -right-24 -top-24 h-72 w-72 rounded-full bg-fire/20 blur-3xl" />
            <div className="eyebrow mb-4">{d.about.questionTitle}</div>
            <blockquote className="relative max-w-4xl text-[clamp(1.3rem,2.4vw,2rem)] font-medium leading-snug tracking-[-0.02em] text-fg">
              “{d.about.question}”
            </blockquote>
          </figure>
        </Reveal>
      </Container>

      <Container className="grid gap-4 py-8 md:grid-cols-2">
        <Reveal>
          <div className="h-full rounded-2xl border border-line p-6">
            <h2 className="text-lg font-semibold">{d.about.motivationTitle}</h2>
            <p className="mt-3 text-[14.5px] leading-relaxed text-muted">{d.about.motivation}</p>
            <p className="mt-3 text-[14.5px] leading-relaxed text-muted">{d.about.whyItaly}</p>
          </div>
        </Reveal>
        <Reveal delay={0.06}>
          <div className="h-full rounded-2xl border border-line p-6">
            <h2 className="flex items-center gap-2 text-lg font-semibold">
              <GraduationCap size={18} className="text-fire-ink" /> {d.about.contextTitle}
            </h2>
            <dl className="mt-4 space-y-3 text-[14px]">
              <div>
                <dt className="text-[12px] text-faint">{d.about.contextInstitution}</dt>
                <dd className="text-fg-2">{site.institution}</dd>
              </div>
              <div>
                <dt className="text-[12px] text-faint">{d.about.contextProgramme}</dt>
                <dd className="text-fg-2">
                  {site.programme} · {site.location}
                </dd>
              </div>
              <div>
                <dt className="text-[12px] text-faint">{d.about.contextCohort}</dt>
                <dd className="text-fg-2">{site.cohort}</dd>
              </div>
              <div>
                <dt className="text-[12px] text-faint">{d.about.contextModule}</dt>
                <dd className="text-fg-2">{site.module}</dd>
              </div>
              <div>
                <dt className="flex items-center gap-1.5 text-[12px] text-faint">
                  <Users size={13} /> {d.about.contextTeam}
                </dt>
                {site.team.length ? (
                  <dd className="mt-1.5">
                    <ul className="space-y-2">
                      {site.team.map((m) => (
                        <li key={m.name} className="flex flex-wrap items-center gap-x-3 gap-y-1">
                          <span className="text-fg-2">{m.name}</span>
                          <span className="flex items-center gap-1.5">
                            {m.linkedin && (
                              <a
                                href={m.linkedin}
                                target="_blank"
                                rel="noreferrer"
                                aria-label={f(d.about.linkedinOf, { name: m.name })}
                                title={f(d.about.linkedinOf, { name: m.name })}
                                className="grid size-7 place-items-center rounded-lg border border-line text-muted transition-colors hover:border-fire-ink hover:text-fg"
                              >
                                <LinkedinIcon size={13} />
                              </a>
                            )}
                            {m.github && (
                              <a
                                href={m.github}
                                target="_blank"
                                rel="noreferrer"
                                aria-label={f(d.about.githubOf, { name: m.name })}
                                title={f(d.about.githubOf, { name: m.name })}
                                className="grid size-7 place-items-center rounded-lg border border-line text-muted transition-colors hover:border-fire-ink hover:text-fg"
                              >
                                <GithubIcon size={13} />
                              </a>
                            )}
                          </span>
                        </li>
                      ))}
                    </ul>
                    <p className="mt-2 text-[12.5px] text-faint">{d.about.teamJoint}</p>
                  </dd>
                ) : (
                  <dd className="text-fg-2">{d.about.teamPending}</dd>
                )}
              </div>
            </dl>
          </div>
        </Reveal>
      </Container>

      <Container className="py-14">
        <SectionHeader title={d.about.sourcesTitle} />
        <div className="grid gap-4 lg:grid-cols-[1fr_1.3fr]">
          <div className="space-y-4">
            <div className="rounded-2xl border border-line p-6">
              <h3 className="flex items-center gap-2 text-[15px] font-semibold">
                <Database size={16} className="text-fire-ink" /> {d.about.dataTitle}
              </h3>
              <ul className="mt-3 space-y-3 text-[13.5px]">
                {site.data.map((r) => (
                  <li key={r.url}>
                    <a href={r.url} target="_blank" rel="noreferrer" className="group text-fg-2 hover:text-fg">
                      {r.label} <ArrowUpRight size={13} className="inline text-faint group-hover:text-fire-ink" />
                    </a>
                  </li>
                ))}
              </ul>
              <p className="mt-4 text-[12.5px] leading-relaxed text-muted">
                {d.about.dataLicence}{" "}
                <a
                  href="https://creativecommons.org/licenses/by/4.0/"
                  target="_blank"
                  rel="noreferrer"
                  className="underline decoration-line underline-offset-2 hover:text-fg"
                >
                  CC BY 4.0
                </a>
              </p>
            </div>
            <div className="rounded-2xl border border-line p-6">
              <h3 className="text-[15px] font-semibold">{d.about.toolsTitle}</h3>
              <ul className="mt-3 space-y-1.5 text-[13.5px] text-muted">
                {site.tools.map((t) => (
                  <li key={t}>{t}</li>
                ))}
              </ul>
            </div>
          </div>
          <div className="rounded-2xl border border-line p-6">
            <h3 className="flex items-center gap-2 text-[15px] font-semibold">
              <BookOpen size={16} className="text-fire-ink" /> {d.about.refsTitle}
            </h3>
            <ol className="mt-3 space-y-3 text-[13.5px]">
              {site.references.map((r, i) => (
                <li key={r.url} className="grid grid-cols-[1.6rem_1fr]">
                  <span className="font-mono text-[11px] text-faint">[{i + 1}]</span>
                  <a href={r.url} target="_blank" rel="noreferrer" className="group text-fg-2 hover:text-fg">
                    {r.label} <ArrowUpRight size={13} className="inline text-faint group-hover:text-fire-ink" />
                  </a>
                </li>
              ))}
            </ol>
          </div>
        </div>
      </Container>

      <Container className="py-14">
        <SectionHeader title={d.about.reproTitle} lead={d.about.reproBody} />
        <div className="grid gap-4 lg:grid-cols-[1.3fr_1fr]">
          <div className="overflow-hidden rounded-2xl border border-line bg-[#0b0d12] text-[#d9dde5]">
            <div className="flex items-center gap-2 border-b border-white/10 px-4 py-2.5 text-[12px] text-white/50">
              <Terminal size={14} /> Terminal
            </div>
            <ol className="space-y-3 p-5 font-mono text-[12.5px]">
              {cmds.map((c, i) => (
                <li key={c}>
                  <div className="mb-0.5 text-[11px] text-white/40"># {d.about.reproSteps[i]}</div>
                  <div className="break-all">
                    <span className="text-[#ff8a57]">$</span> {c}
                  </div>
                </li>
              ))}
            </ol>
          </div>
          <div className="space-y-4">
            <div className="rounded-2xl border border-line p-6">
              <h3 className="flex items-center gap-2 text-[15px] font-semibold">
                <Check size={16} className="text-ok" /> {d.about.validationTitle}
              </h3>
              <p className="mt-2 text-[13.5px] text-muted">
                {f(d.about.validationBody, { passed, total: meta.validation.length, date: fmt.date(meta.generatedAt.slice(0, 10)) })}
              </p>
              <Disclosure title={d.about.validationShow} className="mt-3">
                <ul className="thin-scroll max-h-72 space-y-1 overflow-y-auto font-mono text-[11px]">
                  {meta.validation.map((v) => (
                    <li key={v.check} className="flex gap-2">
                      <span className={v.passed ? "text-ok" : "text-bad"}>{v.passed ? "✓" : "✗"}</span>
                      <span className="text-fg-2">
                        {v.check}
                        {v.detail && <span className="text-faint"> – {v.detail}</span>}
                      </span>
                    </li>
                  ))}
                </ul>
              </Disclosure>
              <Disclosure title={d.about.hashes}>
                <ul className="space-y-1.5 font-mono text-[10.5px]">
                  {meta.sources.map((s) => (
                    <li key={s.path} className="break-all">
                      <span className="text-fg-2">{s.path}</span>
                      <br />
                      <span className="text-faint">{s.sha256}</span>
                    </li>
                  ))}
                </ul>
              </Disclosure>
            </div>
            <a
              href={site.github}
              target="_blank"
              rel="noreferrer"
              className="group flex items-center justify-between rounded-2xl border border-line p-6 transition-colors hover:bg-surface-2"
            >
              <span className="flex items-center gap-3 text-[15px] font-semibold">
                <GithubIcon size={18} /> {d.about.githubCta}
              </span>
              <ArrowUpRight size={18} className="text-faint transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-fire-ink" />
            </a>
          </div>
        </div>
      </Container>

      <Container className="py-14">
        <SectionHeader title={d.method.limitsTitle} />
        <ul className="grid gap-2.5 md:grid-cols-2">
          {d.method.limits.map((l) => (
            <li key={l.title} className="rounded-xl border border-line p-4 text-[13.5px]">
              <span className="font-medium text-fg">{l.title}.</span> <span className="text-muted">{l.body}</span>
            </li>
          ))}
        </ul>
      </Container>

      <Container className="py-10">
        <h2 className="eyebrow mb-3">{d.about.licensesTitle}</h2>
        <ul className="space-y-1 text-[12.5px] text-muted">
          {d.about.licenses.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </Container>
    </div>
  );
}
