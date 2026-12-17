import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const components: React.ComponentProps<typeof ReactMarkdown>['components'] = {
  h1: ({ children }) => <h3 className="mb-4 mt-6 text-xl font-bold tracking-tight text-slate-900 first:mt-0">{children}</h3>,
  h2: ({ children }) => <h3 className="mb-3 mt-6 text-lg font-bold text-slate-900 first:mt-0">{children}</h3>,
  h3: ({ children }) => <h4 className="mb-2 mt-5 text-base font-bold text-slate-900 first:mt-0">{children}</h4>,
  p: ({ children }) => <p className="my-4 whitespace-pre-line leading-7 text-slate-700 first:mt-0 last:mb-0">{children}</p>,
  strong: ({ children }) => <strong className="font-bold text-slate-900">{children}</strong>,
  ul: ({ children }) => <ul className="my-4 list-disc space-y-2 pl-6 leading-7 text-slate-700">{children}</ul>,
  ol: ({ children }) => <ol className="my-4 list-decimal space-y-2 pl-6 leading-7 text-slate-700">{children}</ol>,
  a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer" className="break-words text-blue-700 underline">{children}</a>,
  blockquote: ({ children }) => <blockquote className="my-4 border-l-4 border-blue-200 bg-blue-50 px-4 py-1">{children}</blockquote>,
  table: ({ children }) => <div className="my-5 overflow-x-auto rounded-lg border border-slate-200"><table className="w-full min-w-[360px] text-left text-sm">{children}</table></div>,
  th: ({ children }) => <th className="bg-slate-50 px-4 py-3 font-semibold text-slate-800">{children}</th>,
  td: ({ children }) => <td className="border-t border-slate-100 px-4 py-3 align-top text-slate-700">{children}</td>,
  hr: () => <hr className="my-6 border-slate-200" />,
};

export const SpecialistBrief: React.FC<{ content: string }> = ({ content }) => (
  <div className="min-w-0 break-words text-base">
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{content}</ReactMarkdown>
  </div>
);
