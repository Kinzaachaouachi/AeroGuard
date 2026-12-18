import React from 'react';

export default function Card({ title, icon: Icon, children, aside, className = '' }) {
  return <section className={className ? `panel ${className}` : 'panel'}>
    <div className="panel-head"><h2>{Icon && <Icon size={17} strokeWidth={1.8}/>} {Icon ? ' ' : ''}{title}</h2>{aside}</div>
    {children}
  </section>;
}
