import React, { Fragment } from 'react'
import PropTypes from 'prop-types'
import NextLink from 'next/link'
import classNames from 'classnames'

import Icon from './icon'
import { InlineCode } from './inlineCode'
import classes from '../styles/link.module.sass'
import { isString, isImage } from './util'
import siteMetadata from '../../meta/site.json'

const listUrlInternal = [siteMetadata.companyUrl.replace(/^https?:\/\//, '')]
const Whitespace = ({ children }) => (
    // Ensure that links are always wrapped in spaces
    <> {children} </>
)

function getIcon(dest) {
    if (/(github.com)/.test(dest)) return 'code'
    return null
}

/**
 * @param {Omit<React.ComponentProps<typeof NextLink>, 'href' | 'ref'> & {
 *   to?: string,
 *   href?: string,
 *   noLinkLayout?: boolean,
 *   hideIcon?: boolean,
 *   ws?: boolean,
 *   forceExternal?: boolean,
 * }} props
 */
export default function Link({
    children,
    to,
    href,
    onClick,
    noLinkLayout = false,
    hideIcon = false,
    ws = false,
    forceExternal = false,
    className,
    ...other
}) {
    const dest = to || href
    const external = forceExternal || /(http(s?)):\/\//gi.test(dest)
    const icon = getIcon(dest)
    const withIcon = !noLinkLayout && !hideIcon && !!icon && !isImage(children)
    const sourceWithText = withIcon && isString(children)
    const isInlineCode = React.isValidElement(children) && children.type === InlineCode
    const linkClassNames = classNames(classes.root, className, {
        [classes['no-link-layout']]: noLinkLayout,
        [classes['inline-code']]: isInlineCode,
        [classes.nowrap]: (withIcon && !sourceWithText) || icon === 'network',
        [classes['with-icon']]: withIcon,
    })
    const Wrapper = ws ? Whitespace : Fragment
    const content = (
        <>
            {sourceWithText ? <span className={classes['source-text']}>{children}</span> : children}
            {withIcon && <Icon name={icon} width={16} inline className={classes.icon} />}
        </>
    )

    if (!external) {
        if ((dest && /^#/.test(dest)) || onClick) {
            return (
                <Wrapper>
                    <NextLink href={dest} onClick={onClick} className={linkClassNames}>
                        {children}
                    </NextLink>
                </Wrapper>
            )
        }
        return (
            <Wrapper>
                <NextLink href={dest} className={linkClassNames} {...other}>
                    {content}
                </NextLink>
            </Wrapper>
        )
    }

    const isInternal = listUrlInternal.some((urlInternal) => dest.includes(urlInternal))
    const relTarget = isInternal ? {} : { rel: 'noopener nofollow noreferrer', target: '_blank' }
    return (
        <Wrapper>
            <NextLink href={dest} className={linkClassNames} {...relTarget} {...other}>
                {content}
            </NextLink>
        </Wrapper>
    )
}

export const OptionalLink = ({ to, href, children, ...props }) => {
    const dest = to || href
    return dest ? (
        <Link to={dest} {...props}>
            {children}
        </Link>
    ) : (
        children || null
    )
}

Link.propTypes = {
    children: PropTypes.node.isRequired,
    to: PropTypes.string,
    href: PropTypes.string,
    onClick: PropTypes.func,
    noLinkLayout: PropTypes.bool,
    hideIcon: PropTypes.bool,
    ws: PropTypes.bool,
    className: PropTypes.string,
}
