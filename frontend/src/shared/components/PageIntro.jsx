import React from 'react';

export default function PageIntro({ eyebrow, title, description }) {
  return <div className="page-intro"><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>;
}
