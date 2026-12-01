export default function PageHeader({ eyebrow, title, description, action, children }) {
  return <div className="mb-7 flex flex-col justify-between gap-4 sm:mb-8 sm:flex-row sm:items-end"><div><p className="mb-2 text-[10px] font-bold uppercase tracking-[.2em] text-[#78933a]">{eyebrow}</p><h1 className="font-display text-[25px] font-extrabold tracking-[-.04em] text-[#172338] dark:text-white sm:text-[30px]">{title}</h1>{description && <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500 dark:text-slate-400">{description}</p>}</div>{action || children}</div>
}
